"""Centered, unitary transforms and zero-filled Cartesian FFT reconstruction."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contracts import CartesianKSpace, ImageVolume, ProcessingResult


def centered_transform(
    array: ArrayLike,
    axes: tuple[int, ...] | None = None,
    *,
    inverse: bool = False,
) -> NDArray[np.complex128]:
    """Transform selected axes with their zero-frequency bins at the center.

    Forward: ``fftshift(fftn(ifftshift(a), norm='ortho'))``; inverse uses
    ``ifftn`` with the same shifts and scaling. This is the November reference
    convention. ``axes=None`` means all axes; negative axes are supported.

    Calculation and output use complex128, retaining complex64 input precision
    without an implicit downcast. This adds no SNR normalization, filtering,
    amplitude correction, or spatial reorientation. The input is never modified.
    """
    data = np.asarray(array)
    if data.ndim == 0 or data.size == 0:
        raise ValueError("Transform input must be a nonempty array")
    if data.dtype.kind not in "iufc":
        raise ValueError("Transform input must be real or complex numeric data")
    if (data.dtype.kind == "f" and data.dtype.itemsize > 8) or (
        data.dtype.kind == "c" and data.dtype.itemsize > 16
    ):
        raise ValueError("Extended-precision transforms are not supported")
    if not np.isfinite(data).all():
        raise ValueError("Transform input must contain finite values")
    if type(inverse) is not bool:
        raise TypeError("inverse must be bool")
    if axes is None:
        axes = tuple(range(data.ndim))
    if not isinstance(axes, tuple) or not axes:
        raise ValueError("axes must be a nonempty tuple of distinct axis indices")
    if any(isinstance(axis, (bool, np.bool_)) or not isinstance(axis, Integral) for axis in axes):
        raise ValueError("Axis indices must be integers")
    if any(axis < -data.ndim or axis >= data.ndim for axis in axes):
        raise ValueError("Axis index is out of bounds")
    axes = tuple(int(axis) % data.ndim for axis in axes)
    if len(set(axes)) != len(axes):
        raise ValueError("Transform axes must be distinct")
    transform = np.fft.ifftn if inverse else np.fft.fftn
    shifted = np.fft.ifftshift(data, axes=axes)
    result = np.fft.fftshift(transform(shifted, axes=axes, norm="ortho"), axes=axes)
    result = result.astype(np.complex128, copy=False)
    if not np.isfinite(result).all():
        raise ValueError("Transform output is nonfinite; input amplitude is out of range")
    return result


def reconstruct_fft(kspace: CartesianKSpace, *, output_units: str = "brightness") -> ProcessingResult:
    """Reconstruct Cartesian ``(z, y, x)`` data using zero-filled unitary FFT.

    The input contract already requires unacquired readouts to be zero. They
    remain zero; no completion, density compensation, or recovery of missing
    information is performed. The original measured mask is retained in the
    result, including acquired zeros. Geometry and source metadata are retained.

    ``output_units`` labels the unitary image amplitudes; it does not rescale
    them. A saved image using NumPy's default inverse scaling differs by
    ``sqrt(z*y*x)``. That comparison conversion is deliberately not applied here.
    """
    if not isinstance(kspace, CartesianKSpace):
        raise TypeError("reconstruct_fft requires CartesianKSpace")
    acquired = int(np.count_nonzero(kspace.measured_mask))
    total = int(kspace.measured_mask.size)
    image = ImageVolume(
        data=centered_transform(kspace.data, (0, 1, 2), inverse=True),
        units=output_units,
        geometry=kspace.geometry,
        metadata=kspace.metadata,
    )
    return ProcessingResult(
        non_denoised=image,
        measured_mask=kspace.measured_mask,
        provenance={
            "reconstruction": {
                "method": "fft",
                "axes_zyx": (0, 1, 2),
                "transform": "centered_unitary",
                "fully_sampled": acquired == total,
                "sampling_treatment": "fully_sampled" if acquired == total else "zero_filled",
                "acquired_readouts": acquired,
                "total_readouts": total,
                "acquired_fraction": acquired / total,
                "support_source": kspace.metadata.get("support_source", "provided_mask"),
                "shape_zyx": kspace.data.shape,
                "input_dtype": str(kspace.data.dtype),
                "output_dtype": str(image.data.dtype),
                "filtering": None,
                "normalization": None,
            }
        },
    )

