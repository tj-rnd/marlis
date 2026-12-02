"""Build a directional DWI series and fit the apparent diffusion coefficient."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy import ndimage

from .dwi import DwiPlan, build_dwi, central_line_b_value


DEFAULT_AMPLITUDES_MTM = (0.0, 12.0, 24.0)
ADC_DEFAULT_PHASE2 = 40
DEFAULT_ADC_THRESHOLD_FRACTION = 0.13


@dataclass(frozen=True)
class AdcWeighting:
    amplitude_mtm: float
    central_b: float
    plan: DwiPlan


def adc_series_amplitudes(amplitudes_mtm: ArrayLike = DEFAULT_AMPLITUDES_MTM) -> tuple[float, ...]:
    """Validate programmed amplitudes and keep their acquisition order."""
    amplitudes = np.asarray(amplitudes_mtm, dtype=float)
    if (amplitudes.ndim != 1 or amplitudes.size < 2 or not np.all(np.isfinite(amplitudes))
            or np.any(amplitudes < 0) or len(np.unique(amplitudes)) != len(amplitudes)):
        raise ValueError("Enter at least two distinct nonnegative amplitudes in mT/m.")
    return tuple(map(float, amplitudes))


def build_adc_series(
    *, system: pp.Opts, amplitudes_mtm: ArrayLike = DEFAULT_AMPLITUDES_MTM,
    n_ph2: int = ADC_DEFAULT_PHASE2, **dwi_parameters,
) -> tuple[AdcWeighting, ...]:
    """Build one matching DWI image per diffusion amplitude in acquisition order."""
    series = []
    for amplitude in adc_series_amplitudes(amplitudes_mtm):
        plan = build_dwi(system=system, diff_grad_amplitude=amplitude,
                         n_ph2=n_ph2, **dwi_parameters)
        central_b = central_line_b_value(plan)
        series.append(AdcWeighting(amplitude, central_b, plan))
    if len({image.central_b for image in series}) != len(series):
        raise ValueError("ADC mapping requires distinct central-line b-values.")
    return tuple(series)


@dataclass(frozen=True)
class AdcMap:
    values_mm2_per_s: NDArray[np.float64]
    valid: NDArray[np.bool_]


def fit_adc_map(
    images: ArrayLike, b_values: ArrayLike, *, threshold_fraction: float = DEFAULT_ADC_THRESHOLD_FRACTION,
) -> AdcMap:
    """Fit log magnitude against nominal b inside a smoothed low-b reference mask."""
    data = np.asarray(images)
    b = np.asarray(b_values, dtype=float)
    if (data.ndim != 4 or min(data.shape) == 0 or b.shape != (data.shape[0],)
            or len(b) < 2 or not np.all(np.isfinite(b)) or np.any(b[1:] <= b[:-1])):
        raise ValueError("Supply matching [weighting, ph2, ph1, readout] images and increasing fit b-values.")
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("ADC mask threshold fraction must be in [0, 1).")
    magnitude = np.abs(data)
    reference = np.where(np.isfinite(magnitude[0]), magnitude[0], 0)
    smooth = ndimage.gaussian_filter(reference, 1.5)
    components, count = ndimage.label(smooth > threshold_fraction * smooth.max())
    mask = np.zeros(reference.shape, dtype=bool)
    if count:
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        mask = components == (1 + np.argmax(sizes[1:]))
        mask = np.stack([ndimage.binary_fill_holes(plane) for plane in mask])
        mask &= reference > 0.05 * reference.max()
    valid = mask & np.all(np.isfinite(magnitude) & (magnitude > 0), axis=0)
    centered = b - b.mean()
    adc = np.full(reference.shape, np.nan)
    adc[valid] = -(centered @ np.log(magnitude[:, valid])) / (centered @ centered)
    return AdcMap(adc, valid)
