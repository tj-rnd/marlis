"""Build and fit a nonselective inversion-recovery spin-echo series."""

from dataclasses import dataclass
from math import ceil, floor
from types import SimpleNamespace

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.optimize import minimize_scalar

from .t1_map import DEFAULT_INVERSION_TIMES_S, t1_series_times


@dataclass(frozen=True)
class T1MeasurementPlan:
    inversion_times_s: tuple[float, ...]
    n_scans: int
    te: float
    recovery_delay_s: float
    _system: pp.Opts
    _inversion: SimpleNamespace
    _excitation: SimpleNamespace
    _refocusing: SimpleNamespace
    _adc: SimpleNamespace
    _rf_block_s: float
    _refocus_block_s: float
    _adc_block_s: float
    _refocus_start_s: float
    _adc_start_s: float
    _receiver_tail_s: float

    @property
    def duration_s(self) -> float:
        readout_s = self._adc_start_s + self._adc_block_s
        shots_s = sum(self.inversion_times_s) + len(self.inversion_times_s) * (self.recovery_delay_s + readout_s)
        return self.n_scans * shots_s + self._receiver_tail_s

    def _append_shot(self, sequence: pp.Sequence, ti: float) -> None:
        if self.recovery_delay_s:
            sequence.add_block(pp.make_delay(self.recovery_delay_s))
        rf_block = pp.make_delay(self._rf_block_s)
        sequence.add_block(self._inversion, rf_block)
        if ti > self._rf_block_s:
            sequence.add_block(pp.make_delay(ti - self._rf_block_s))
        sequence.add_block(self._excitation, rf_block)
        if self._refocus_start_s > self._rf_block_s:
            sequence.add_block(pp.make_delay(self._refocus_start_s - self._rf_block_s))
        sequence.add_block(self._refocusing, pp.make_delay(self._refocus_block_s))
        gap = self._adc_start_s - self._refocus_start_s - self._refocus_block_s
        if gap > 0:
            sequence.add_block(pp.make_delay(gap))
        sequence.add_block(self._adc, pp.make_delay(self._adc_block_s))

    def _build(self, times_s: tuple[float, ...], scans: int) -> pp.Sequence:
        sequence = pp.Sequence(self._system)
        for _scan in range(scans):
            for ti in times_s:
                self._append_shot(sequence, ti)
        # Actual receiver dwell may be longer than the Pulseq request.
        sequence.add_block(pp.make_delay(self._receiver_tail_s))
        for name, value in {
            "Name": "t1_measurement", "InversionTimes": times_s, "TE": self.te,
            "ReadoutSamples": self._adc.num_samples, "DwellTime": self._adc.dwell,
            "Scans": scans, "Duration": float(sum(sequence.block_durations.values())),
            "RecoveryDelay": self.recovery_delay_s, "RFDuration": self._inversion.shape_dur,
            "RFExcPhaseDeg": np.rad2deg(self._excitation.phase_offset),
            "RFRefPhaseDeg": np.rad2deg(self._refocusing.phase_offset),
            "ADCShift": 0.0, "ShimMode": "AcquisitionOffsets",
        }.items():
            sequence.set_definition(name, value)
        if self._refocusing.shape_dur != self._excitation.shape_dur:
            sequence.set_definition("RFRefocusingDuration", self._refocusing.shape_dur)
        valid, errors = sequence.check_timing()
        if not valid:
            raise ValueError(f"Pulseq timing check failed: {errors}")
        return sequence

    def build_tr(self, index: int) -> pp.Sequence:
        """Preview one inversion and its spin echo at the selected TI."""
        return self._build((self.inversion_times_s[index],), 1)

    def build(self) -> pp.Sequence:
        """Build the full acquisition in scan-major, then TI order."""
        return self._build(self.inversion_times_s, self.n_scans)


def _require_raster(value: float, raster: float, name: str) -> float:
    ticks = round(value / raster)
    if abs(value / raster - ticks) > 1e-6:
        raise ValueError(f"{name} must fit the Pulseq timing raster.")
    return ticks * raster


def plan_t1_measurement(
    *,
    system: pp.Opts,
    inversion_times_s: ArrayLike = DEFAULT_INVERSION_TIMES_S,
    recovery_delay_s: float = 5.0,
    te: float = 10e-3,
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    n_readout: int = 120,
    dwell: float = 10e-6,
    n_scans: int = 1,
    tx_exc_phase_deg: float = 0.0,
    tx_ref_phase_deg: float = 90.0,
    freq_offset: float = 0.0,
) -> T1MeasurementPlan:
    """Plan one fixed-TE spin echo for every prescribed inversion time.

    TI is elapsed time between the centers of the inversion and excitation
    pulses. Each shot starts with the same recovery delay before its
    inversion. Double-duration refocusing keeps the pulse area and echo
    timing fixed. Static shims are applied by the acquisition controller.
    """
    if not isinstance(double_refocus_duration, (bool, np.bool_)):
        raise ValueError("Double refocus duration must be true or false.")
    times = t1_series_times(inversion_times_s)
    for name, value in (("Readout samples", n_readout), ("Scans", n_scans)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    values = (te, rf_duration, dwell, tx_exc_phase_deg, tx_ref_phase_deg, freq_offset, recovery_delay_s)
    if not np.all(np.isfinite(values)) or min(te, rf_duration, dwell) <= 0 or recovery_delay_s < 0:
        raise ValueError("Times and phases must be finite, and RF, dwell and TE must be positive.")

    raster = system.block_duration_raster
    times = t1_series_times(tuple(_require_raster(ti, raster, "Inversion time") for ti in times))
    recovery_delay_s = _require_raster(recovery_delay_s, raster, "Recovery delay")
    half_te_s = _require_raster(te / 2, raster, "Half the echo time")
    rf_duration = _require_raster(rf_duration, system.rf_raster_time, "RF duration")
    dwell = _require_raster(dwell, system.adc_raster_time, "Dwell")
    if min(rf_duration, dwell) <= 0:
        raise ValueError("RF duration and dwell must each span at least one raster tick.")

    def rf(angle, phase, use, duration):
        return pp.make_block_pulse(
            np.deg2rad(angle), duration=duration, delay=system.rf_dead_time,
            phase_offset=np.deg2rad(phase), freq_offset=freq_offset, use=use, system=system,
        )

    inversion = rf(180, 0, "inversion", rf_duration)
    excitation = rf(90, tx_exc_phase_deg, "excitation", rf_duration)
    refocus_duration_s = 2 * rf_duration if double_refocus_duration else rf_duration
    refocusing = rf(180, tx_ref_phase_deg, "refocusing", refocus_duration_s)
    refocus_start_s = _require_raster(
        half_te_s - (refocusing.center - excitation.center), raster, "Refocusing start",
    )
    rf_block_s = ceil(pp.calc_duration(excitation) / raster - 1e-9) * raster
    refocus_block_s = ceil(pp.calc_duration(refocusing) / raster - 1e-9) * raster
    if min(times) < rf_block_s or refocus_start_s < rf_block_s:
        raise ValueError("The inversion or echo time is too short for the RF pulses.")

    # Start the ADC at the closest receiver delay on its timing raster.
    # This allows odd sample counts without treating a fractional dwell
    # at the middle of the ADC as an extra block delay.
    excitation_center = excitation.delay + excitation.center
    readout_half_s = n_readout * dwell / 2
    ideal_adc_start_s = 2 * half_te_s + excitation_center - readout_half_s
    delay_raster = system.rf_raster_time
    minimum_delay = ceil(system.adc_dead_time / delay_raster - 1e-9) * delay_raster
    adc_start_s = floor((ideal_adc_start_s - minimum_delay) / raster + 1e-9) * raster
    adc_delay_s = round((ideal_adc_start_s - adc_start_s) / delay_raster) * delay_raster
    adc_delay_s = max(minimum_delay, adc_delay_s)
    if adc_start_s + raster * 1e-6 < refocus_start_s + refocus_block_s:
        raise ValueError("The echo time is too short to fit the ADC after the refocusing pulse.")

    adc = pp.make_adc(
        n_readout, dwell=dwell, delay=adc_delay_s, freq_offset=freq_offset, phase_offset=0, system=system,
    )
    adc_block_s = ceil(pp.calc_duration(adc) / raster - 1e-9) * raster
    effective_te = adc_start_s + adc.delay + readout_half_s - excitation_center
    receiver_tail_s = ceil(1e-3 / raster - 1e-9) * raster
    return T1MeasurementPlan(
        times, n_scans, effective_te, recovery_delay_s, system, inversion, excitation, refocusing,
        adc, rf_block_s, refocus_block_s, adc_block_s, refocus_start_s, adc_start_s, receiver_tail_s,
    )


def build_t1_measurement(**parameters) -> pp.Sequence:
    """Build the complete inversion-recovery acquisition."""
    return plan_t1_measurement(**parameters).build()


@dataclass(frozen=True)
class T1MeasurementFit:
    center_complex: NDArray[np.complex128]
    magnitude: NDArray[np.float64]
    relaxation_s: float | None
    fit_times_s: NDArray[np.float64]
    fitted: NDArray[np.float64]


def fit_t1_measurement(
    times_s: ArrayLike,
    data: ArrayLike,
    *,
    center_samples: int = 5,
) -> T1MeasurementFit:
    """Fit |A - B exp(-TI / T1)| to the magnitude of the complex echo means.

    Data axes are scan, TI in acquisition order, and ADC sample. A and B
    are independent positive amplitudes. Both sides of the recovery
    minimum can contribute without estimating a receive phase.
    """
    times = np.asarray(t1_series_times(times_s))
    samples = np.asarray(data)
    if (samples.ndim != 3 or samples.shape[1] != times.size or 0 in samples.shape
            or not np.iscomplexobj(samples) or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex data with axes [scan, inversion time, ADC sample].")
    if type(center_samples) is not int or not 1 <= center_samples <= samples.shape[2]:
        raise ValueError("Center samples must be an integer within the ADC readout.")
    start = (samples.shape[2] - center_samples) // 2
    center = samples[:, :, start:start + center_samples].mean(axis=(0, 2), dtype=np.complex128)
    magnitude = np.abs(center)
    missing = T1MeasurementFit(center, magnitude, None, np.empty(0), np.empty(0))
    scale = magnitude.max()
    if scale == 0 or np.ptp(magnitude) <= scale * 1e-8:
        return missing

    order = np.argsort(times)
    sorted_times = times[order]
    offsets = sorted_times - sorted_times[0]
    y = magnitude[order] / scale

    # A monotonic signed recovery crosses zero at most once. Enumerating
    # that crossing profiles out the two linear amplitudes for each T1.
    negative = np.arange(y.size) < np.arange(y.size + 1)[:, None]
    signed = np.where(negative, -y, y)
    signed_mean = signed.mean(axis=1)

    def profile(log_t1):
        recovered = -np.expm1(-offsets / np.exp(log_t1))
        centered = recovered - recovered.mean()
        amplitude = (signed @ centered) / np.dot(centered, centered)
        intercept = signed_mean - amplitude * recovered.mean()
        predicted = intercept[:, None] + amplitude[:, None] * recovered
        error = np.sum((predicted - signed) ** 2, axis=1)
        error[(amplitude <= 0) | (intercept + amplitude <= 0)] = np.inf
        return error, intercept, amplitude

    gap = np.min(np.diff(sorted_times))
    grid = np.linspace(np.log(gap) - np.log(1000), np.log(offsets[-1]) + np.log(1000), 121)
    errors = np.array([profile(t)[0] for t in grid])
    best_steps = errors.argmin(axis=0)
    candidates = []
    for split, best in enumerate(best_steps):
        if not 0 < best < len(grid) - 1 or not np.isfinite(errors[best, split]):
            continue
        fit = minimize_scalar(
            lambda t: min(profile(t)[0][split], y.size + 1),
            bounds=(grid[best - 1], grid[best + 1]), method="bounded",
            options={"xatol": 1e-8},
        )
        score = profile(fit.x)[0][split]
        if fit.success and np.isfinite(score):
            candidates.append((score, fit.x, split))
    if not candidates:
        return missing

    _, log_t1, split = min(candidates)
    relaxation = float(np.exp(log_t1))
    _, intercepts, amplitudes = profile(log_t1)
    intercept, amplitude = intercepts[split], amplitudes[split]
    fit_times = np.linspace(sorted_times[0], sorted_times[-1], 200)
    fitted = scale * np.abs(intercept - amplitude * np.expm1(-(fit_times - sorted_times[0]) / relaxation))
    return T1MeasurementFit(center, magnitude, relaxation, fit_times, fitted)
