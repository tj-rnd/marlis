"""Interpolate a field-map plane for display on the same physical extent."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def interpolate_field_slice(values, index: int, factor: int):
    """Sample a ZYX field at index/factor and at finer in-plane voxel centers."""
    if factor == 1:
        return values[index]

    # Sample only the native plane(s) contributing to this display slice.
    lower, remainder = divmod(index, factor)
    upper = lower + int(remainder != 0)
    source = values[lower:upper + 1]
    supported = np.isfinite(source)
    rows, columns = values.shape[1:]
    grid = (np.arange(lower, upper + 1), np.arange(rows), np.arange(columns))
    y = (np.arange(rows * factor) + 0.5) / factor - 0.5 if rows > 1 else np.zeros(1)
    x = (np.arange(columns * factor) + 0.5) / factor - 0.5 if columns > 1 else np.zeros(1)
    positions = np.empty((len(y), len(x), 3))
    positions[..., 0] = lower + remainder / factor
    positions[..., 1] = y[:, None]
    positions[..., 2] = x[None, :]

    valid_at = RegularGridInterpolator(grid, supported.astype(float), bounds_error=False, fill_value=0)
    field_at = RegularGridInterpolator(grid, np.where(supported, source, 0), bounds_error=False, fill_value=0)
    valid = valid_at(positions) >= 1 - 1e-12
    return np.where(valid, field_at(positions), np.nan)
