"""Plan RAPID and analyse reconstructed diffusion magnitudes in physical XYZ.

For the RAPID quality assurance method, see De Santis S, Evans CJ, Jones DK.
RAPID: a routine assurance pipeline for imaging of diffusion.
Magn Reson Med. 2013;70(2):490-496. https://doi.org/10.1002/mrm.24465
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import differential_evolution

from .adc import AdcWeighting
from .dwi import build_dwi


DIRECTIONS = (
    (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0),
    (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, -1, 1), (-1, 1, 1),
)
DEFAULT_AMPLITUDES_MTM = (4., 8., 12.)
DEFAULTS = dict(diff_flat_time=.04, diff_delta=.06, prep_te=.12,
                n_readout=40, n_ph1=40, n_ph2=12)
DEFAULT_RAPID_THRESHOLD_FRACTION = 0.20
UNIFORM_DISPERSION = float(np.degrees(np.arccos(1 / np.sqrt(3))))


def direction_label(index):
    if index == 0:
        return "Reference"
    vector = DIRECTIONS[index - 1]
    name = "".join(("-" if value < 0 else "+" if i else "") + axis
                   for i, (axis, value) in enumerate((pair for pair in zip("XYZ", vector) if pair[1])))
    return f"Dir {index:02d} · {name}"


def rapid_series_schedule(*, amplitudes_mtm=DEFAULT_AMPLITUDES_MTM, **dwi_parameters):
    """Return DWI parameters and the ordered pairs of direction ID and amplitude."""
    amplitudes = np.asarray(amplitudes_mtm, dtype=float)
    if (amplitudes.ndim != 1 or len(amplitudes) < 3
            or not np.all(np.isfinite(amplitudes) & (amplitudes > 0))
            or len(set(amplitudes)) != len(amplitudes)):
        raise ValueError("Supply at least three distinct positive diffusion amplitudes in mT/m.")
    params = DEFAULTS | dwi_parameters
    if min(params[key] for key in ("n_readout", "n_ph1", "n_ph2")) < 3:
        raise ValueError("RAPID requires at least three voxels on each axis for its interior mask.")
    ordered_amplitudes = sorted(map(float, amplitudes))
    schedule = ((0, 0.), *((i, a) for i in range(1, len(DIRECTIONS) + 1) for a in ordered_amplitudes), (0, 0.))
    return params, schedule


def build_rapid_series(*, system, amplitudes_mtm=DEFAULT_AMPLITUDES_MTM, **dwi_parameters):
    """Return the DWI plans and corresponding IDs (0 means a reference)."""
    params, schedule = rapid_series_schedule(amplitudes_mtm=amplitudes_mtm, **dwi_parameters)
    series = []
    for index, amplitude in schedule:
        if index == 0 and series:
            series.append(series[0])
            continue
        plan = build_dwi(system=system, diff_direction=DIRECTIONS[max(0, index - 1)],
                         diff_grad_amplitude=amplitude, **params)
        rows = plan.window_order
        lines = rows[(rows[:, 0] == 2) & (rows[:, 1] == 0), 2:]
        _, ph1, ph2 = plan.sequence.definitions["Matrix"]
        distance = np.sum((lines - [(ph2 - 1) / 2, (ph1 - 1) / 2]) ** 2, axis=1)
        b = np.trace(plan.b_matrices_s_per_mm2[distance == distance.min()].mean(axis=0))
        series.append(AdcWeighting(amplitude, float(b), plan))
    return tuple(series), tuple(index for index, _ in schedule)


def _mask(reference, weighted, *, threshold_fraction=DEFAULT_RAPID_THRESHOLD_FRACTION):
    return binary_erosion((reference > threshold_fraction * reference.max())
                          & np.all(np.isfinite(weighted) & (weighted > 0), axis=0))


def _log_fit(b, log_signal):
    centered = b - b.mean()
    slope = np.sum(centered[:, None] * log_signal, axis=0) / (centered @ centered)
    return slope, log_signal.mean(axis=0) - b.mean() * slope


def directional_adc(reference, images, b):
    """Fit the acquired direction using the starting reference for the live mask."""
    signals = np.abs(images)
    reference = np.abs(reference)
    roi = _mask(reference, np.concatenate((reference[None], signals)))
    adc = np.full(roi.shape, np.nan)
    adc[roi] = -_log_fit(np.asarray(b), np.log(signals[:, roi]))[0]
    return adc


def _principal_axes(coefficients):
    xx, yy, zz, xy, xz, yz = coefficients
    tensor = np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))).transpose(2, 0, 1)
    _, vectors = np.linalg.eigh(tensor)
    axes = vectors[:, :, -1]
    moments, basis = np.linalg.eigh(axes.T @ axes / len(axes))
    dispersion = np.degrees(np.arccos(np.sqrt(np.clip(moments[-1], 0, 1))))
    return axes, basis[:, -1], float(dispersion)


def _agreement(design, adc):
    inverse = np.linalg.pinv(design)
    axes, dominant, observed = _principal_axes(inverse @ adc)
    fitted = design @ inverse @ adc
    residual = adc - fitted
    rng = np.random.default_rng(20261118)
    dispersions = [observed]
    for _ in range(99):
        resampled = fitted + residual * rng.choice((-1, 1), residual.shape)
        dispersions.append(_principal_axes(inverse @ resampled)[2])
    mean, sd = np.mean(dispersions), np.std(dispersions, ddof=1)
    return axes, dominant, observed, (mean - 3 * sd, mean + 3 * sd)


@dataclass(frozen=True)
class RapidAnalysis:
    reference: np.ndarray
    mask: np.ndarray
    b: np.ndarray
    reference_b: float
    relative_signal: np.ndarray
    directional_maps: np.ndarray
    residuals: np.ndarray
    mean_diffusivity: np.ndarray
    principal_axes: np.ndarray
    dominant_axis: np.ndarray
    dispersion_deg: float
    interval_deg: tuple[float, float]


def analyze_rapid(images, direction_ids, b_values, *, threshold_fraction=DEFAULT_RAPID_THRESHOLD_FRACTION):
    """Fit positive shells within the eroded mask from the mean reference image."""
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("RAPID mask threshold fraction must be in [0, 1).")
    signals = np.abs(np.asarray(images, dtype=np.complex128))
    ids, b = np.asarray(direction_ids), np.asarray(b_values, dtype=float)
    if (signals.ndim != 4 or ids.shape != (len(signals),) or b.shape != ids.shape
            or set(ids) != set(range(13)) or np.count_nonzero(ids == 0) != 2
            or not np.all(np.isfinite(b))):
        raise ValueError("RAPID analysis requires two references and all 12 directions.")
    rows = [np.flatnonzero(ids == i) for i in range(1, 13)]
    if len({len(row) for row in rows}) != 1 or len(rows[0]) < 3:
        raise ValueError("RAPID requires the same number of positive shells in each direction.")
    indices = np.stack([row[np.argsort(b[row])] for row in rows])
    b_by_direction = b[indices]
    if np.any(b_by_direction <= 0) or np.any(np.diff(b_by_direction, axis=1) <= 0):
        raise ValueError("RAPID requires distinct positive b-values in each direction.")
    refs = signals[ids == 0]
    reference = refs.mean(axis=0)
    roi = _mask(reference, signals, threshold_fraction=threshold_fraction)
    if not roi.any():
        raise ValueError("The shared RAPID interior mask is empty.")
    weighted = signals[:, roi][indices]
    # Shells share programmed amplitudes. Preserve each direction's actual central b.
    shell_b = b_by_direction.mean(axis=0)
    log_shells = np.log(weighted.mean(axis=0) / refs[0, roi])
    slope, intercept = _log_fit(shell_b, log_shells)
    residuals = shell_b[:, None] * slope + intercept - log_shells
    adc = np.stack([-_log_fit(grid, np.log(signal))[0] for grid, signal in zip(b_by_direction, weighted)])
    design = _tensor_design()
    md = np.full(roi.shape, np.nan)
    md[roi] = (np.linalg.pinv(design) @ adc)[:3].mean(axis=0)
    maps = np.full((12, *roi.shape), np.nan)
    maps[:, roi] = adc
    axes, dominant, dispersion, interval = _agreement(design, adc)
    return RapidAnalysis(reference, roi, b_by_direction, float(b[ids == 0].mean()),
                         100 * weighted.mean(axis=-1) / reference[roi].mean(),
                         maps, residuals, md, axes, dominant, dispersion, interval)


def _tensor_design():
    vectors = np.asarray(DIRECTIONS, dtype=float)
    x, y, z = (vectors / np.linalg.norm(vectors, axis=1)[:, None]).T
    return np.column_stack((x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z))


@dataclass(frozen=True)
class RelativeGradientFit:
    multipliers: np.ndarray
    principal_axes: np.ndarray
    dominant_axis: np.ndarray
    dispersion_deg: float
    interval_deg: tuple[float, float]
    converged: bool


def fit_relative_gradient(result: RapidAnalysis) -> RelativeGradientFit:
    """Fit diagonal scale ratios, with no scanner writeback or absolute calibration."""
    adc = result.directional_maps[:, result.mask]
    design = _tensor_design()
    coefficients = np.linalg.pinv(design) @ adc

    def basis_scales(log_ratios):
        x, y, z = np.exp(np.r_[0., log_ratios])
        return np.array((x*x, y*y, z*z, x*y, x*z, y*z))

    def objective(log_ratios):
        # Scaling the full-rank design columns is equivalent to scaling the tensor coefficients.
        dispersion = _principal_axes(coefficients / basis_scales(log_ratios)[:, None])[2]
        return abs(54.74 - dispersion)

    bound = np.log(2)
    searches = [
        differential_evolution(objective, [(-bound, bound)] * 2, rng=np.random.default_rng(seed),
                               tol=1e-8, atol=1e-8, polish=False, maxiter=160)
        for seed in (20261123, 20261124)
    ]
    best = min(searches, key=lambda trial: trial.fun)
    scales = np.exp(np.r_[0., best.x])
    corrected = design * basis_scales(best.x)
    axes, dominant, dispersion, interval = _agreement(corrected, adc)
    return RelativeGradientFit(scales[None, :] / scales[:, None], axes, dominant, dispersion, interval,
                               all(trial.success for trial in searches))
