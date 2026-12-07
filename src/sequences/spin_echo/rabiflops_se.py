"""Build Spin Echo Rabiflops and estimate RF scale from the measured peak."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from .spin_echo import DEFAULT_RF_DURATION_S, build_spin_echo


def _increasing_amplitudes(values: ArrayLike) -> NDArray[np.float64]:
    amplitudes = np.asarray(values)
    if (amplitudes.ndim != 1 or amplitudes.size < 2 or amplitudes.dtype.kind not in "fiu"
            or not np.all(np.isfinite(amplitudes)) or amplitudes[0] <= 0
            or np.any(amplitudes[1:] <= amplitudes[:-1])):
        raise ValueError("Supply at least two positive, finite, increasing amplitudes.")
    return amplitudes.astype(float)


def build_rabiflops_se(
    *,
    system: pp.Opts,
    amplitudes_hz: ArrayLike,
    refocusing_ratio: float = 2.0,
    rf_duration: float = DEFAULT_RF_DURATION_S,
    double_refocus_duration: bool = False,
    n_scans: int = 1,
    n_dummies: int = 0,
    **echo_parameters,
) -> pp.Sequence:
    """Sweep excitation amplitudes in Hz with a fixed refocusing-to-excitation RF area ratio."""
    amplitudes = _increasing_amplitudes(amplitudes_hz)
    if not np.isfinite(refocusing_ratio) or refocusing_ratio <= 0:
        raise ValueError("Refocusing ratio must be finite and positive.")

    sequence = pp.Sequence(system)
    for amplitude in amplitudes:
        area_deg = 360 * amplitude * rf_duration
        segment = build_spin_echo(
            system=system, rf_duration=rf_duration, flip_exc_deg=area_deg,
            flip_ref_deg=area_deg * refocusing_ratio, n_scans=n_scans,
            n_dummies=n_dummies, double_refocus_duration=double_refocus_duration, **echo_parameters,
        )
        for index in segment.block_events:
            block = segment.get_block(index)
            events = [event for event in (block.rf, block.adc) if event is not None]
            sequence.add_block(pp.make_delay(block.block_duration), *events)

    for name, value in segment.definitions.items():
        sequence.set_definition(name, value)
    for name, value in {
        "Name": "spin_echo_rabiflops", "Amplitudes_Hz": amplitudes,
        "RefocusingRatio": refocusing_ratio, "ScansPerAmplitude": n_scans,
        "DummiesPerAmplitude": n_dummies,
    }.items():
        sequence.set_definition(name, value)
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


def _build_calibration(
    *, system: pp.Opts, rf_full_scale_hz: float,
    start_percent: float = 4.0, end_percent: float = 15.0, n_amplitudes: int = 10,
    refocusing_ratio: float = 2.0, double_refocus_duration: bool = False,
    **echo_parameters,
):
    amplitude_ratio = refocusing_ratio / 2 if double_refocus_duration else refocusing_ratio
    if (not np.all(np.isfinite((rf_full_scale_hz,
                                start_percent, end_percent, refocusing_ratio)))
            or rf_full_scale_hz <= 0 or refocusing_ratio <= 0
            or not 0 < start_percent < end_percent <= 100
            or end_percent * amplitude_ratio > 100):
        raise ValueError("Both RF pulses must stay within 0 to 100% of digital full scale.")
    if type(n_amplitudes) is not int or n_amplitudes < 2:
        raise ValueError("Rabiflops requires at least two amplitudes.")
    percentages = np.linspace(start_percent, end_percent, n_amplitudes)
    return build_rabiflops_se(
        system=system, amplitudes_hz=percentages / 100 * rf_full_scale_hz,
        refocusing_ratio=refocusing_ratio, double_refocus_duration=double_refocus_duration,
        **echo_parameters,
    ), percentages


@dataclass(frozen=True)
class EchoRabiflopsAnalysis:
    amplitudes_percent: NDArray[np.float64]
    averages: NDArray[np.complexfloating]
    peaks: NDArray[np.float64]
    best_index: int
    best_excitation_percent: float
    best_refocusing_percent: float
    proposed_rf_full_scale_hz: float | None


def analyze_rabiflops_se(
    windows: ArrayLike,
    amplitudes_percent: ArrayLike,
    *,
    rf_duration: float,
    refocusing_ratio: float,
    refocusing_duration: float | None = None,
) -> EchoRabiflopsAnalysis:
    """Find the strongest measured echo in [amplitude, scan, sample] data."""
    percentages = _increasing_amplitudes(amplitudes_percent)
    if refocusing_duration is None:
        refocusing_duration = rf_duration
    durations_and_ratio = (rf_duration, refocusing_duration, refocusing_ratio)
    if not np.all(np.isfinite(durations_and_ratio)) or min(durations_and_ratio) <= 0:
        raise ValueError("RF durations and the refocusing area ratio must be finite and positive.")
    amplitude_ratio = refocusing_ratio * (rf_duration / refocusing_duration)
    if max(percentages[-1], percentages[-1] * amplitude_ratio) > 100:
        raise ValueError("Both RF pulses must stay within 0 to 100% of digital full scale.")
    samples = np.asarray(windows)
    if (samples.ndim != 3 or min(samples.shape) == 0 or samples.shape[0] != len(percentages)
            or not np.iscomplexobj(samples) or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex data with axes [amplitude, scan, sample].")
    averages = samples.mean(axis=1)
    peaks = np.max(np.abs(averages), axis=-1)
    if not np.all(np.isfinite(peaks)):
        raise ValueError("Echo peaks must be finite.")
    best = int(np.argmax(peaks))
    excitation_percent = float(percentages[best])
    proposal = None
    if refocusing_ratio == 2.0 and 0 < best < len(peaks) - 1 and peaks[best] > 0:
        proposal = 100 / (4 * rf_duration * excitation_percent)
    return EchoRabiflopsAnalysis(
        percentages, averages, peaks, best, excitation_percent,
        excitation_percent * amplitude_ratio, proposal,
    )


@dataclass(frozen=True)
class EchoRabiflopsResult:
    samples: NDArray[np.complexfloating]
    dwell_s: float | None
    status: str
    analysis: EchoRabiflopsAnalysis | None


def run_rabiflops_se(acquire, *, system: pp.Opts, **parameters) -> EchoRabiflopsResult:
    """Execute through a callback returning (complex samples, effective dwell, status)."""
    sequence, percentages = _build_calibration(system=system, **parameters)
    windows, dwell, status = acquire(sequence)
    scans = sequence.definitions["ScansPerAmplitude"]
    count = sequence.definitions["ReadoutSamples"]
    expected = len(percentages) * scans
    samples = np.asarray(windows)
    if status == "failed" and samples.shape == (0,):
        samples = np.empty((0, count), dtype=complex)
    if (samples.ndim != 2 or samples.shape[1] != count or len(samples) > expected
            or not np.iscomplexobj(samples) or not np.all(np.isfinite(samples))):
        raise ValueError("Rabiflops received invalid ADC sample dimensions or values.")
    if dwell is None:
        if len(samples) or status == "completed":
            raise ValueError("Supply the effective dwell for received samples.")
    elif not np.isfinite(dwell) or dwell <= 0:
        raise ValueError("Effective dwell must be finite and positive.")
    if status == "failed":
        return EchoRabiflopsResult(samples, dwell, status, None)
    if status != "completed" or len(samples) != expected:
        raise ValueError("A completed Rabiflops run requires all planned ADC windows.")
    analysis = analyze_rabiflops_se(
        samples.reshape(len(percentages), scans, count), percentages,
        rf_duration=sequence.definitions["RFDuration"],
        refocusing_ratio=sequence.definitions["RefocusingRatio"],
        refocusing_duration=sequence.definitions.get("RFRefocusingDuration"),
    )
    return EchoRabiflopsResult(samples, dwell, status, analysis)
