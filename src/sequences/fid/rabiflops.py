"""Build, analyze and run a continuous transmit calibration sweep."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from .fid import _append_fid_scans, _fid_fft


def build_rabiflops(
    *,
    system: pp.Opts,
    amplitudes_hz: ArrayLike,
    tr: float = 1.0,
    rf_duration: float = 200e-6,
    acq_delay: float = 2e-3,
    n_readout: int = 512,
    dwell: float = 50e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Encode ascending nominal RF amplitudes in Hz in a single Pulseq program.

    Times are in seconds. The frequency offset in Hz applies to RF and ADC,
    both with phase fixed at zero. ADC windows are ordered by amplitude,
    then scan. Each amplitude starts with its own dummy scans without ADC.
    """
    amplitudes = np.asarray(amplitudes_hz)
    if (amplitudes.ndim != 1 or amplitudes.size < 2 or not np.issubdtype(amplitudes.dtype, np.number)
            or np.iscomplexobj(amplitudes) or not np.all(np.isfinite(amplitudes))
            or np.any(amplitudes <= 0) or np.any(amplitudes[1:] <= amplitudes[:-1])):
        raise ValueError("Supply at least two positive, finite and strictly increasing RF amplitudes.")
    for name, count, minimum in (
        ("n_readout", n_readout, 1), ("n_scans", n_scans, 1), ("n_dummies", n_dummies, 0),
    ):
        if (isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer))
                or count < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.all(np.isfinite((tr, rf_duration, acq_delay, dwell, freq_offset))):
        raise ValueError("Rabiflops timing and frequency must be finite.")
    if min(tr, rf_duration, dwell) <= 0 or acq_delay < 0:
        raise ValueError("TR, RF duration and dwell must be positive. Acquisition delay must be nonnegative.")
    rf_steps = rf_duration / system.rf_raster_time
    if not np.isclose(rf_steps, round(rf_steps), rtol=0, atol=1e-6):
        raise ValueError("RF duration must fit the RF raster.")

    sequence = pp.Sequence(system)
    adc = pp.make_adc(n_readout, dwell=dwell, delay=system.adc_dead_time,
                      freq_offset=freq_offset, system=system)
    for amplitude in amplitudes:
        rf = pp.make_block_pulse(
            np.deg2rad(360.0 * float(amplitude) * rf_duration), duration=rf_duration,
            delay=system.rf_dead_time, freq_offset=freq_offset,
            system=system, use="excitation",
        )
        _append_fid_scans(
            sequence, rf, adc, tr=tr, rf_duration=rf_duration, acq_delay=acq_delay,
            n_scans=n_scans, n_dummies=n_dummies,
        )

    for name, value in {
        "Name": "rabiflops", "TR": tr, "RFDuration": rf_duration,
        "AcquisitionDelay": acq_delay, "ReadoutSamples": n_readout, "DwellTime": dwell,
        "Amplitudes_Hz": amplitudes, "ScansPerAmplitude": n_scans,
        "DummiesPerAmplitude": n_dummies, "ShimMode": "AcquisitionOffsets",
    }.items():
        sequence.set_definition(name, value)
    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


@dataclass(frozen=True)
class RabiflopsAnalysis:
    time_s: NDArray[np.float64]
    average: NDArray[np.complexfloating]
    frequency_hz: NDArray[np.float64]
    spectra: NDArray[np.complexfloating]
    integration_mask: NDArray[np.bool_]
    integrals: NDArray[np.float64]
    fit_parameters: tuple[float, float, float, float] | None
    rf_90_percent: float | None
    proposed_rf_full_scale_hz: float | None
    fit_detail: str


@dataclass(frozen=True)
class RabiflopsResult:
    amplitudes_percent: NDArray[np.float64]
    amplitudes_hz: NDArray[np.float64]
    samples: NDArray[np.complexfloating]
    dwell_s: float | None
    status: Literal["completed", "failed"]
    analysis: RabiflopsAnalysis | None


def _rabi_response(x, amplitude, efficiency, damping, offset):
    return amplitude * (1 - damping * x) * np.abs(np.sin(efficiency * x)) + offset


def _fit_response(x, integrals):
    spread = np.ptp(integrals)
    if len(x) < 5 or spread <= 0:
        return None, "Fit needs at least five points with varying response."
    peaks, _ = find_peaks(integrals, prominence=0.1 * spread)
    first_peak = x[peaks[0]] if peaks.size else x[np.argmax(integrals)]
    try:
        parameters, _ = curve_fit(
            _rabi_response, x, integrals,
            p0=(spread, np.pi / (2 * first_peak), 0, np.min(integrals)),
            bounds=([0, 0, 0, 0], [np.inf, np.inf, 1 / x.max(), np.inf]),
            maxfev=20_000,
        )
    except (ValueError, RuntimeError) as error:
        return None, f"Rabi fit unavailable: {error}"
    if not np.all(np.isfinite(parameters)) or parameters[1] <= 0:
        return None, "Rabi fit has invalid parameters."
    return tuple(float(value) for value in parameters), ""


def _spectral_response(windows, *, dwell_s, integration_width_hz, phase_width_hz):
    """Measure the phase-corrected spectral integral per RF sweep point."""
    time_s, mean_signal, frequency, spectra = _fid_fft(windows, dwell_s)
    spectra *= dwell_s
    phase_mask = np.abs(frequency) <= phase_width_hz / 2
    integration_mask = np.abs(frequency) <= integration_width_hz / 2
    if phase_mask.sum() < 2 or integration_mask.sum() < 2:
        raise ValueError("Phase and integration windows must contain at least two frequency bins.")
    phase_integral = trapezoid(spectra[:, phase_mask], frequency[phase_mask], axis=-1)
    spectra *= np.exp(-1j * np.angle(phase_integral)[:, None])
    integrals = trapezoid(spectra[:, integration_mask].real, frequency[integration_mask], axis=-1)
    if not np.all(np.isfinite(integrals)):
        raise ValueError("Rabiflops produced nonfinite spectral integrals.")
    return time_s, mean_signal, frequency, spectra, integration_mask, integrals


def analyze_rabiflops(
    data: ArrayLike,
    amplitudes_percent: ArrayLike,
    *,
    dwell_s: float,
    rf_duration: float,
    integration_width_hz: float = 5000.0,
    phase_width_hz: float = 50_000.0,
    exclude_last: int = 0,
) -> RabiflopsAnalysis:
    """Analyze a complete sweep with axes [amplitude, scan, sample]."""
    windows = np.asarray(data)
    percentages = np.asarray(amplitudes_percent, dtype=float)
    if (windows.ndim != 3 or min(windows.shape) == 0 or not np.iscomplexobj(windows)
            or not np.all(np.isfinite(windows))):
        raise ValueError("Supply finite complex ADC data with axes [amplitude, scan, sample].")
    if (percentages.shape != (len(windows),) or percentages.size < 2
            or not np.all(np.isfinite(percentages)) or percentages[0] <= 0 or percentages[-1] > 100
            or np.any(np.diff(percentages) <= 0)):
        raise ValueError("Supply one strictly increasing digital amplitude per group, in (0, 100].")
    scales = (dwell_s, rf_duration, integration_width_hz, phase_width_hz)
    if not all(isfinite(value) and value > 0 for value in scales):
        raise ValueError("Dwell, RF duration and spectral widths must be finite and positive.")
    if type(exclude_last) is not int or not 0 <= exclude_last < len(percentages):
        raise ValueError("Exclusion count must leave at least one measured amplitude.")

    time_s, mean_signal, frequency, spectra, integration_mask, integrals = _spectral_response(
        windows, dwell_s=dwell_s, integration_width_hz=integration_width_hz, phase_width_hz=phase_width_hz,
    )

    fit_count = len(percentages) - exclude_last
    fit_amplitudes = percentages[:fit_count]
    fit, detail = _fit_response(fit_amplitudes, integrals[:fit_count])
    rf_90 = proposed_scale = None
    if fit is not None:
        rf_90 = np.pi / (2 * fit[1])
        if fit_amplitudes[0] <= rf_90 <= fit_amplitudes[-1]:
            proposed_scale = 100 / (4 * rf_duration * rf_90)
        else:
            detail = "Fitted 90-degree amplitude lies outside the measured fit range."

    return RabiflopsAnalysis(
        time_s, mean_signal, frequency, spectra,
        integration_mask, integrals, fit, rf_90, proposed_scale, detail,
    )


def run_rabiflops(
    acquire: Callable[[pp.Sequence], tuple[ArrayLike, float | None, Literal["completed", "failed"]]],
    *,
    system: pp.Opts,
    rf_full_scale_hz: float,
    start_percent: float = 4.0,
    end_percent: float = 15.0,
    n_amplitudes: int = 10,
    n_scans: int = 1,
    rf_duration: float = 200e-6,
    integration_width_hz: float = 5000.0,
    phase_width_hz: float = 50_000.0,
    exclude_last: int = 0,
    **sequence_parameters,
) -> RabiflopsResult:
    """Acquire a bounded sweep with the controller's current RF scale.

    The acquisition function takes a Pulseq sequence and returns
    ``(samples, dwell_s, status)``. Samples are complex with axes
    [window, sample] in Pulseq ADC order. Dwell is the common effective
    sample interval in seconds. Use ``([], None, "failed")`` if no window
    was received.
    Supply the RF scale used to execute the sequence.
    Failed acquisitions retain the received windows and skip analysis.
    A completed acquisition can propose a new scale for separate acceptance.
    """
    if not isfinite(rf_full_scale_hz) or rf_full_scale_hz <= 0:
        raise ValueError("Current controller RF full scale must be finite and positive.")
    if not all(isfinite(value) for value in (start_percent, end_percent)):
        raise ValueError("Rabiflops percentages must be finite.")
    if not 0 < start_percent < end_percent <= 100:
        raise ValueError("Require 0 < start < end <= 100 percent digital amplitude.")
    if type(n_amplitudes) is not int or n_amplitudes < 2:
        raise ValueError("Rabiflops requires at least two amplitudes.")
    if type(exclude_last) is not int or not 0 <= exclude_last < n_amplitudes:
        raise ValueError("Exclusion count must leave at least one measured amplitude.")
    if not all(isfinite(value) and value > 0 for value in (integration_width_hz, phase_width_hz)):
        raise ValueError("Spectral window widths must be finite and positive.")

    percentages = np.linspace(start_percent, end_percent, n_amplitudes)
    amplitudes_hz = percentages / 100 * rf_full_scale_hz
    sequence = build_rabiflops(
        system=system, amplitudes_hz=amplitudes_hz, n_scans=n_scans,
        rf_duration=rf_duration, **sequence_parameters,
    )
    acquired_samples, dwell_s, status = acquire(sequence)
    if status not in ("completed", "failed"):
        raise ValueError("Rabiflops status must be 'completed' or 'failed'.")
    expected_windows = n_amplitudes * n_scans
    sample_count = sequence.definitions["ReadoutSamples"]
    samples = np.asarray(acquired_samples)
    if status == "failed" and samples.shape == (0,):
        samples = np.empty((0, sample_count), dtype=complex)
    if samples.ndim != 2 or samples.shape[1] != sample_count or len(samples) > expected_windows:
        raise ValueError("Rabiflops received the wrong ADC sample count or shape.")
    if not np.iscomplexobj(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("Rabiflops requires finite complex ADC samples.")
    if dwell_s is None:
        if len(samples) or status == "completed":
            raise ValueError("Rabiflops requires the effective dwell for received samples.")
    elif not isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("Rabiflops effective dwell must be finite and positive.")
    if status == "failed":
        return RabiflopsResult(percentages, amplitudes_hz, samples, dwell_s, status, None)
    if len(samples) != expected_windows:
        raise ValueError("Rabiflops requires all the planned ADC windows.")

    data = samples.reshape(n_amplitudes, n_scans, sample_count)
    analysis = analyze_rabiflops(
        data, percentages, dwell_s=dwell_s, rf_duration=rf_duration,
        integration_width_hz=integration_width_hz, phase_width_hz=phase_width_hz,
        exclude_last=exclude_last,
    )
    return RabiflopsResult(percentages, amplitudes_hz, samples, dwell_s, status, analysis)
