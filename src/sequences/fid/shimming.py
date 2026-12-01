"""FID-based measurement and calibration of static XYZ shim offsets."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, log
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
import pypulseq as pp

from .fid import FidAnalysis, analyze_fid, build_fid


ShimOffsets = tuple[float, float, float]


@dataclass(frozen=True)
class ShimMeasurement:
    offsets_mt_per_m: ShimOffsets
    role: str
    peak_magnitude: float
    fid: FidAnalysis


@dataclass(frozen=True)
class ShimmingResult:
    status: Literal["completed", "failed"]
    measurements: tuple[ShimMeasurement, ...]
    proposed_offsets_mt_per_m: ShimOffsets | None
    detail: str = ""


def build_shimming(
    *,
    system: pp.Opts,
    tr: float = 500e-3,
    rf_duration: float = 200e-6,
    flip_angle_deg: float = 90.0,
    acq_delay: float = 2e-3,
    n_readout: int = 1000,
    dwell: float = 50e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build one FID for measuring a shim setting supplied at acquisition."""
    sequence = build_fid(
        system=system, tr=tr, rf_duration=rf_duration, flip_angle_deg=flip_angle_deg,
        acq_delay=acq_delay, n_readout=n_readout, dwell=dwell, n_scans=n_scans,
        n_dummies=n_dummies, freq_offset=freq_offset,
    )
    sequence.set_definition("Name", "shimming")
    return sequence


def analyze_shimming(
    windows: ArrayLike, *, dwell_s: float, peak_width_hz: float = 10_000.0,
) -> tuple[FidAnalysis, float]:
    """Measure the largest dwell-scaled FFT magnitude in a band about zero Hz.

    The full band width is in Hz. A width of zero uses all bins.
    """
    fid = analyze_fid(windows, dwell_s=dwell_s)
    if not np.isfinite(peak_width_hz) or not 0 <= peak_width_hz <= 1 / dwell_s:
        raise ValueError("Shim peak width must lie within the effective acquisition bandwidth.")
    mask = np.abs(fid.frequency_hz) <= peak_width_hz / 2
    if peak_width_hz == 0:
        mask[:] = True
    if not mask.any():
        raise ValueError("Shim peak band contains no FFT bins.")
    peak = float(np.max(np.abs(fid.spectrum[mask])) * dwell_s)
    if not np.isfinite(peak):
        raise ValueError("Shim peak magnitude must be finite.")
    return fid, peak


def run_shimming(
    acquire: Callable[
        [pp.Sequence, ShimOffsets],
        tuple[ArrayLike, float | None, Literal["completed", "failed"]],
    ],
    *,
    sequence: pp.Sequence,
    initial_offsets_mt_per_m: ShimOffsets,
    start_range_mt_per_m: float = 0.2,
    end_range_mt_per_m: float = 0.01,
    range_factor: float = 0.75,
    peak_width_hz: float = 10_000.0,
    on_trial: Callable[[str], None] | None = None,
    on_measurement: Callable[[ShimMeasurement], None] | None = None,
) -> ShimmingResult:
    """Search XYZ in order, then remeasure the best setting as a proposal.

    Build the sequence with build_shimming. The callable applies each XYZ
    setting and returns complex [scan, sample] windows, effective dwell in
    seconds and terminal status. An optional observer receives the role
    before each trial starts. A second observer can receive each measured trial.
    This routine leaves any profile update to the caller.
    """
    if sequence.definitions.get("Name") != "shimming":
        raise ValueError("Supply a sequence from build_shimming.")
    requested_dwell = sequence.definitions["DwellTime"]
    if not np.isfinite(peak_width_hz) or not 0 <= peak_width_hz <= 1 / requested_dwell:
        raise ValueError("Shim peak width must lie within the requested acquisition bandwidth.")

    def analyze(samples, *, dwell_s):
        return analyze_shimming(samples, dwell_s=dwell_s, peak_width_hz=peak_width_hz)

    return _search_shims(
        acquire, analyze, sequence=sequence, initial_offsets_mt_per_m=initial_offsets_mt_per_m,
        start_range_mt_per_m=start_range_mt_per_m,
        end_range_mt_per_m=end_range_mt_per_m, range_factor=range_factor,
        on_trial=on_trial, on_measurement=on_measurement,
        empty_validation_detail="Final shim spectrum has no signal in the peak band.",
    )


def shim_search_rounds(start: float, end: float, factor: float) -> int:
    if not np.isfinite((start, end, factor)).all() or not 0 < end < start or not 0 < factor < 1:
        raise ValueError("Require finite ranges with 0 < end range < start range and 0 < range factor < 1.")
    if start * factor >= start:
        raise ValueError("The range factor does not reduce the shim range at this precision.")
    rounds = max(1, ceil((log(end) - log(start)) / log(factor)))
    if rounds > 1 and start * factor ** (rounds - 1) <= end:
        return rounds - 1
    if start * factor ** rounds > end:
        return rounds + 1
    return rounds


def _search_shims(
    acquire, analyze, *, sequence, initial_offsets_mt_per_m,
    start_range_mt_per_m, end_range_mt_per_m, range_factor,
    on_trial, on_measurement, empty_validation_detail,
) -> ShimmingResult:
    initial = np.asarray(initial_offsets_mt_per_m, dtype=float)
    if initial.shape != (3,) or not np.isfinite(initial).all():
        raise ValueError("Supply three finite initial XYZ offsets.")
    rounds = shim_search_rounds(start_range_mt_per_m, end_range_mt_per_m, range_factor)
    shape = (sequence.definitions["Scans"], sequence.definitions["ReadoutSamples"])

    history: list[ShimMeasurement] = []
    effective_dwell_s = None

    def measure(offsets: ShimOffsets, role: str) -> ShimMeasurement | None:
        nonlocal effective_dwell_s
        if on_trial is not None:
            on_trial(role)
        samples, dwell_s, status = acquire(sequence, offsets)
        if status == "failed":
            return None
        if status != "completed" or dwell_s is None or np.shape(samples) != shape:
            raise ValueError("Shim acquisition must return complete windows and effective dwell.")
        if effective_dwell_s is not None and dwell_s != effective_dwell_s:
            raise ValueError("Shim measurements must use a common effective dwell.")
        fid, peak = analyze(samples, dwell_s=dwell_s)
        effective_dwell_s = dwell_s
        measurement = ShimMeasurement(offsets, role, peak, fid)
        history.append(measurement)
        if on_measurement is not None:
            on_measurement(measurement)
        return measurement

    best = measure(tuple(initial.tolist()), "initial")
    if best is None:
        return ShimmingResult("failed", tuple(history), None, "Initial shim acquisition failed.")
    for round_index in range(rounds):
        search_range = start_range_mt_per_m * range_factor ** round_index
        for axis, label in enumerate("xyz"):
            candidates = []
            for direction, suffix in ((1, "+"), (-1, "-")):
                offsets = list(best.offsets_mt_per_m)
                offsets[axis] += direction * search_range / 2
                measurement = measure(tuple(offsets), label + suffix)
                if measurement is None:
                    return ShimmingResult("failed", tuple(history), None, f"Shim acquisition {label}{suffix} failed.")
                candidates.append(measurement)
            for candidate in reversed(candidates):
                if candidate.peak_magnitude > best.peak_magnitude:
                    best = candidate

    validation = measure(best.offsets_mt_per_m, "validation")
    if validation is None:
        return ShimmingResult("failed", tuple(history), None, "Final shim acquisition failed.")
    if validation.peak_magnitude <= 0:
        return ShimmingResult("failed", tuple(history), None, empty_validation_detail)
    return ShimmingResult("completed", tuple(history), best.offsets_mt_per_m)
