"""Plan an inversion-recovery RARE series and fit longitudinal relaxation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.optimize.elementwise import find_minimum

from ..rare.rare import RarePlan, build_rare


DEFAULT_INVERSION_TIMES_S = (0.025, 0.06, 0.12, 0.22, 0.4, 0.7, 1.1, 1.8)
DEFAULT_T1_TR_S = 2.5
DEFAULT_T1_THRESHOLD_FRACTION = 0.02


@dataclass(frozen=True)
class T1Weighting:
    inversion_time_s: float
    plan: RarePlan


def t1_series_times(inversion_times_s: ArrayLike = DEFAULT_INVERSION_TIMES_S) -> tuple[float, ...]:
    """Validate times in seconds and retain the requested acquisition order."""
    times = np.asarray(inversion_times_s, dtype=float)
    if (times.ndim != 1 or times.size < 3 or not np.all(np.isfinite(times) & (times > 0))
            or len(np.unique(times)) != len(times)):
        raise ValueError("Enter at least three distinct, positive inversion times.")
    return tuple(map(float, times))


def build_t1_series(
    *,
    system: pp.Opts,
    inversion_times_s: ArrayLike = DEFAULT_INVERSION_TIMES_S,
    tr: float = DEFAULT_T1_TR_S,
    **rare_parameters,
) -> tuple[T1Weighting, ...]:
    """Use the unmodified RARE builder once per TI with a common TR and readout."""
    times = t1_series_times(inversion_times_s)
    return tuple(
        T1Weighting(ti, build_rare(system=system, inversion_time=ti, tr=tr, **rare_parameters))
        for ti in times
    )


def _centered_recovery(offsets_s, log_t1):
    """Return centered, normalized increasing recovery curves in columns."""
    recovery = -np.expm1(-offsets_s[:, None] / np.exp(log_t1))
    recovery -= recovery.mean(axis=0)
    return recovery / np.linalg.norm(recovery, axis=0)


def _fit_t1_batch(offsets_s, log_grid, grid_curves, signals):
    """Profile out the two linear amplitudes, then fit T1 in parallel."""
    means = signals.mean(axis=0)
    centered = signals - means
    correlations = grid_curves.T @ centered
    best = correlations.argmax(axis=0)
    columns = np.arange(signals.shape[1])
    selected = (best > 0) & (best < len(log_grid) - 1) & (correlations[best, columns] > 0)
    columns, best = columns[selected], best[selected]
    fitted = np.full(signals.shape[1], np.nan)
    if not len(columns):
        return fitted

    def objective(log_t1, index):
        # For a positive recovery amplitude the residual is minimized by
        # maximizing the projection onto the unit, centered recovery curve.
        templates = _centered_recovery(offsets_s, log_t1)
        return -np.sum(templates * centered[:, index], axis=0)

    result = find_minimum(
        objective, (log_grid[best - 1], log_grid[best], log_grid[best + 1]),
        args=(columns,), tolerances={"xatol": 1e-6},
    )
    columns = columns[result.success]
    t1_s = np.exp(result.x[result.success])
    decay = np.exp(-offsets_s[:, None] / t1_s)
    design = decay.mean(axis=0) - decay
    amplitude = np.sum(design * centered[:, columns], axis=0) / np.sum(design ** 2, axis=0)
    asymptote = means[columns] + amplitude * decay.mean(axis=0)
    valid = np.isfinite(t1_s) & (amplitude > 0) & (asymptote > 0)
    fitted[columns[valid]] = t1_s[valid]
    return fitted


def fit_t1_map(
    images: ArrayLike, inversion_times_s: ArrayLike, *, threshold_fraction: float = DEFAULT_T1_THRESHOLD_FRACTION,
) -> NDArray[np.float64]:
    """Fit signed A - B exp(-TI / T1) voxelwise, returning seconds or NaN.

    The first axis indexes the supplied TIs. The longest TI must be on the
    positive recovery branch and have enough signal to serve as a phase
    reference. Its magnitude must exceed the specified fraction of that
    image's peak. The acquisition must keep the phase stable across the series.
    """
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("T1 reference threshold fraction must be in [0, 1).")
    times = np.asarray(t1_series_times(inversion_times_s))
    data = np.asarray(images)
    if (data.ndim < 2 or data.shape[0] != times.size or data.size == 0
            or not np.issubdtype(data.dtype, np.number)):
        raise ValueError("Supply numeric images with one leading entry per inversion time.")
    data = data.reshape(times.size, -1)
    reference = data[np.argmax(times)]
    magnitude = np.abs(reference)
    finite_reference = np.isfinite(magnitude)
    peak = np.max(magnitude, where=finite_reference, initial=0.0)
    # Omit low-reference background rather than guessing its phase.
    indices = np.flatnonzero(finite_reference & (magnitude > threshold_fraction * peak))
    fitted = np.full(data.shape[1], np.nan)

    offsets_s = times - times.min()
    gap = np.min(np.diff(np.sort(times)))
    # Wide bounds avoid constraining the fit to T1 values inside the TI range.
    log_grid = np.linspace(np.log(gap) - np.log(1000), np.log(times.max()) + np.log(1000), 81)
    grid_curves = _centered_recovery(offsets_s, log_grid)
    for start in range(0, len(indices), 4096):
        columns = indices[start:start + 4096]
        columns = columns[np.all(np.isfinite(data[:, columns]), axis=0)]
        samples = data[:, columns]
        phase = np.conj(reference[columns] / magnitude[columns])
        samples = (samples / np.max(np.abs(samples), axis=0)) * phase
        signals = samples.real
        # A flat curve has no identifiable time constant. Grossly non-collinear
        # complex signals do not share the assumed common phase.
        valid = ((np.ptp(signals, axis=0) > 1e-6)
                 & (np.sum(samples.imag ** 2, axis=0) <= np.sum(signals ** 2, axis=0)))
        if np.any(valid):
            fitted[columns[valid]] = _fit_t1_batch(offsets_s, log_grid, grid_curves, signals[:, valid])
    return fitted.reshape(np.shape(images)[1:])