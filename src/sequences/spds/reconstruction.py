"""Reconstruct Cartesian single-point images and a two-delay field-offset map."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import prod, sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _require_sign(spectrum_to_rf_sign: int) -> None:
    if spectrum_to_rf_sign not in (-1, 1) or isinstance(spectrum_to_rf_sign, (bool, np.bool_)):
        raise ValueError("Spectrum-to-RF sign must be -1 or +1.")


def reconstruct_spds_image(
    windows: ArrayLike,
    *,
    indices_zyx: ArrayLike,
    matrix_xyz: tuple[int, int, int],
    spectrum_to_rf_sign: Literal[-1, 1],
) -> NDArray[np.complex128]:
    """Return a [z, y, x] image of equally weighted scans on the nominal grid.

    Two useful samples are received for each k-space point. The first is
    timed at the intended encoding point. Windows are scan-major, with one
    repeat of indices_zyx per scan. Each index is on the FFT-shifted grid.
    """
    _require_sign(spectrum_to_rf_sign)
    if (len(matrix_xyz) != 3 or any(not isinstance(n, (int, np.integer))
                                    or isinstance(n, (bool, np.bool_)) or n < 1 for n in matrix_xyz)):
        raise ValueError("Supply three positive integer matrix sizes in XYZ order.")
    shape = tuple(reversed(matrix_xyz))
    indices = np.asarray(indices_zyx)
    if (indices.ndim != 2 or indices.shape[1] != 3 or not len(indices)
            or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= shape)
            or len(np.unique(indices, axis=0)) != len(indices)):
        raise ValueError("Supply unique, in-bounds nominal k-space indices in ZYX order.")

    indices = indices.astype(np.intp, copy=False)

    data = np.asarray(windows)
    if (data.ndim != 2 or data.shape[1] != 2 or not len(data) or len(data) % len(indices)
            or not np.iscomplexobj(data) or not np.all(np.isfinite(data))):
        raise ValueError("Supply complete scans of two finite complex samples per k-space point.")

    encoded_samples = data[:, 0].reshape(-1, len(indices)).mean(axis=0, dtype=np.complex128)
    # For even sizes, shift the FFT grid by half a voxel so the FOV centre
    # lies midway between the middle voxels. Odd grids already centre at zero.
    shift_cycles = np.zeros(len(indices))
    for axis, size in enumerate(shape):
        if size % 2 == 0:
            shift_cycles += (indices[:, axis] - size // 2) / (2 * size)
    encoded_samples *= np.exp(-2j * np.pi * spectrum_to_rf_sign * shift_cycles)
    kspace = np.zeros(shape, dtype=np.complex128)
    kspace[tuple(indices.T)] = encoded_samples
    transform = np.fft.ifftn if spectrum_to_rf_sign == -1 else np.fft.fftn
    return np.fft.fftshift(transform(np.fft.ifftshift(kspace), norm="ortho"))


def zero_fill_spds_image(
    image: ArrayLike,
    *,
    factor: int,
    spectrum_to_rf_sign: Literal[-1, 1],
) -> NDArray[np.complexfloating]:
    """Resample a complex SPDS image by centered Fourier padding at the same FOV."""
    _require_sign(spectrum_to_rf_sign)
    if (not isinstance(factor, (int, np.integer))
            or isinstance(factor, (bool, np.bool_)) or factor < 1):
        raise ValueError("The zero padding factor must be a positive integer.")
    values = np.asarray(image)
    if values.ndim != 3 or not values.size or not np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError("Supply a finite, nonempty complex SPDS image in ZYX order.")
    shape = values.shape
    if factor == 1 or shape == (1, 1, 1):
        return values

    target = tuple(size * int(factor) if size > 1 else size for size in shape)
    forward, inverse = (np.fft.fftn, np.fft.ifftn) if spectrum_to_rf_sign == 1 else (np.fft.ifftn, np.fft.fftn)
    kspace = np.fft.fftshift(inverse(np.fft.ifftshift(values), norm="ortho"))

    # Apply the change in half-voxel shift between the two pixel-centred grids.
    insertion = []
    for axis, (size, target_size) in enumerate(zip(shape, target, strict=True)):
        start = target_size // 2 - size // 2
        insertion.append(slice(start, start + size))
        old_shift = 0.5 / size if size % 2 == 0 else 0
        new_shift = 0.5 / target_size if target_size % 2 == 0 else 0
        bins = np.arange(size) - size // 2
        phase = np.exp(-2j * np.pi * spectrum_to_rf_sign * bins * (new_shift - old_shift))
        broadcast = [1] * values.ndim
        broadcast[axis] = size
        kspace *= phase.reshape(broadcast)

    padded = np.zeros(target, dtype=kspace.dtype)
    padded[tuple(insertion)] = kspace
    resampled = np.fft.fftshift(forward(np.fft.ifftshift(padded), norm="ortho"))
    # Orthonormal transforms otherwise scale amplitudes with the larger matrix.
    return resampled * sqrt(prod(target) / prod(shape))


def _unwrap_relative_phase(wrapped, valid, quality):
    """Propagate shortest phase differences along high-signal neighbor edges."""
    nz, ny, nx = valid.shape
    dimensions = ((ny * nx, nz), (nx, ny), (1, nx))
    phase, mask, strength = wrapped.ravel(), valid.ravel(), quality.ravel()
    strength = strength.tolist()
    unwrapped = np.full(phase.shape, np.nan)
    visited = np.zeros(mask.shape, dtype=bool)
    candidates = np.flatnonzero(mask)
    anchors = candidates[np.argsort(-quality.ravel()[candidates], kind="stable")]
    edges = []

    def enqueue_neighbors(index):
        for stride, size in dimensions:
            coordinate = index // stride % size
            if coordinate > 0:
                neighbor = index - stride
                if mask[neighbor] and not visited[neighbor]:
                    heappush(edges, (-min(strength[index], strength[neighbor]), index, neighbor))
            if coordinate + 1 < size:
                neighbor = index + stride
                if mask[neighbor] and not visited[neighbor]:
                    heappush(edges, (-min(strength[index], strength[neighbor]), index, neighbor))

    # The strongest voxel still unvisited begins the next connected component.
    # The queue stays within that component and always searches its strongest edge.
    for candidate in anchors:
        if visited[candidate]:
            continue
        index = int(candidate)
        unwrapped[index] = phase[index]
        visited[index] = True
        enqueue_neighbors(index)
        while edges:
            _, source, neighbor = heappop(edges)
            if visited[neighbor]:
                continue
            delta = (phase[neighbor] - phase[source] + np.pi) % (2 * np.pi) - np.pi
            unwrapped[neighbor] = unwrapped[source] + delta
            visited[neighbor] = True
            enqueue_neighbors(neighbor)

    return unwrapped.reshape(valid.shape)


@dataclass(frozen=True)
class SpdsAnalysis:
    image_a: NDArray[np.complexfloating]
    image_b: NDArray[np.complexfloating]
    delta_b0_t: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]


def analyze_spds(
    image_a: ArrayLike,
    image_b: ArrayLike,
    *,
    delay_a_s: float,
    delay_b_s: float,
    gamma_hz_per_t: float,
    spectrum_to_rf_sign: Literal[-1, 1],
    threshold_fraction: float = 0.10,
    unwrap_phase: bool = True,
) -> SpdsAnalysis:
    """Return carrier-relative field offsets in T on the common image grid.

    For the two-delay SPDS field-estimation method, see Borreguero J,
    Galve F, Algarín JM, Alonso J. Zero-echo-time sequences in highly
    inhomogeneous fields. Magn Reson Med. 2025;93(3):1190-1204.
    https://doi.org/10.1002/mrm.30352

    By default, unwrap the phase difference spatially and independently
    within each connected signal region. The strongest shared-magnitude
    voxel anchors each region to the principal interval. The map retains
    an integer ambiguity of 1/(gamma*(delay_b_s-delay_a_s)) per region.
    Unwrapping assumes phase differences between neighbors are below pi.
    If unwrap_phase is False, keep the principal phase at every voxel.
    Values outside the magnitude mask of either image are NaN.
    """
    _require_sign(spectrum_to_rf_sign)
    a, b = np.asarray(image_a), np.asarray(image_b)
    if (a.ndim != 3 or a.shape != b.shape or not a.size or not np.iscomplexobj(a)
            or not np.iscomplexobj(b) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b))):
        raise ValueError("Supply finite complex images with matching [z, y, x] geometry.")
    if (not np.all(np.isfinite((delay_a_s, delay_b_s, gamma_hz_per_t, threshold_fraction)))
            or not 0 < delay_a_s < delay_b_s or gamma_hz_per_t <= 0
            or not 0 <= threshold_fraction < 1):
        raise ValueError("Supply positive ordered delays and gyromagnetic ratio, and a mask threshold in [0, 1).")
    if not isinstance(unwrap_phase, (bool, np.bool_)):
        raise ValueError("Unwrap phase must be a boolean.")
    magnitude_a, magnitude_b = np.abs(a), np.abs(b)
    peak_a, peak_b = magnitude_a.max(), magnitude_b.max()
    valid = ((magnitude_a > threshold_fraction * peak_a)
             & (magnitude_b > threshold_fraction * peak_b))
    phase_difference = np.full(a.shape, np.nan)
    phase_difference[valid] = np.angle(np.exp(1j * (np.angle(b[valid]) - np.angle(a[valid]))))
    if unwrap_phase and valid.any():
        quality = np.zeros(a.shape)
        quality[valid] = np.minimum(magnitude_a[valid] / peak_a, magnitude_b[valid] / peak_b)
        phase_difference = _unwrap_relative_phase(phase_difference, valid, quality)
    field = phase_difference * (spectrum_to_rf_sign / (2 * np.pi * gamma_hz_per_t * (delay_b_s - delay_a_s)))
    return SpdsAnalysis(a, b, field, valid)
