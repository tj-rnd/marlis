"""Estimate gradient full scale with a projection of a known phantom."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.ndimage import label

from .spin_echo_1d import _projection_input, build_spin_echo_1d


GRADIENT_EFFICIENCY_RF_DURATION_S = 800e-6


def build_gradient_efficiency_projection(
    *, system: pp.Opts, axis: str = "y", fov: float = 0.25, te: float = 15e-3,
    rf_duration: float = GRADIENT_EFFICIENCY_RF_DURATION_S, n_readout: int = 160, n_scans: int = 4,
    double_refocus_duration: bool = False,
    **timing,
) -> pp.Sequence:
    """Build one trial using the gradient-calibration timing defaults."""
    sequence = build_spin_echo_1d(
        system=system, axis=axis, fov=fov, te=te, rf_duration=rf_duration,
        n_readout=n_readout, n_scans=n_scans, double_refocus_duration=double_refocus_duration, **timing,
    )
    sequence.set_definition("Name", "gradient_efficiency")
    return sequence


@dataclass(frozen=True)
class ProjectionWidth:
    length_m: float | None
    center_m: float | None
    left_edge_m: float | None
    right_edge_m: float | None
    threshold: float
    reason: str = ""


def measure_projection_width(
    windows: ArrayLike,
    *,
    dwell_s: float,
    fov_m: float,
    requested_dwell_s: float,
    threshold_fraction: float = 0.02,
    noise_sigma: float = 5.0,
) -> ProjectionWidth:
    """Measure the largest contiguous signal region using background at both edges."""
    position, profile = _calibration_profile(windows, dwell_s, fov_m, requested_dwell_s)
    return _measure_profile(position, profile, threshold_fraction, noise_sigma)


def _calibration_profile(windows, dwell_s, fov_m, requested_dwell_s):
    average, position, _ = _projection_input(
        windows, dwell_s=dwell_s, fov_m=fov_m, requested_dwell_s=requested_dwell_s,
    )
    # Inverse FFT preserves the orientation and normalization of the calibration profile.
    profile = np.abs(np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(average))))
    if not np.all(np.isfinite(profile)):
        raise ValueError("Projection profile must be finite.")
    return position, profile


def _measure_profile(position, profile, threshold_fraction, noise_sigma):
    if (profile.size < 16 or not np.all(np.isfinite((threshold_fraction, noise_sigma)))
            or not 0 < threshold_fraction < 1 or noise_sigma < 0):
        raise ValueError("Use at least 16 samples and valid threshold parameters.")
    edge_count = max(2, len(profile) // 10)
    background = np.r_[profile[:edge_count], profile[-edge_count:]]
    baseline = np.median(background)
    spread = 1.4826 * np.median(np.abs(background - baseline))
    threshold = float(baseline + max(noise_sigma * spread, threshold_fraction * (profile.max() - baseline)))
    regions, _ = label(profile > threshold)
    counts = np.bincount(regions)
    counts[0] = 0
    if counts.max() < 3:
        return ProjectionWidth(None, None, None, None, threshold, "No resolved projection above threshold.")
    indices = np.flatnonzero(regions == np.argmax(counts))
    left, right = indices[0], indices[-1]
    if left <= edge_count or right >= len(profile) - edge_count - 1:
        return ProjectionWidth(None, None, None, None, threshold,
                               "Projection enters the background region; increase the FOV.")
    left_m = float(np.interp(threshold, profile[left - 1:left + 1], position[left - 1:left + 1]))
    right_m = float(np.interp(threshold, profile[right:right + 2][::-1], position[right:right + 2][::-1]))
    return ProjectionWidth(right_m - left_m, (left_m + right_m) / 2, left_m, right_m, threshold)


def phantom_lengths_xyz(
    known_length_m: float | tuple[float, float, float], fov_m: float,
) -> tuple[float, float, float]:
    """Validate a common length or physical XYZ lengths in metres."""
    lengths = np.asarray(known_length_m, dtype=float)
    if lengths.ndim == 0:
        lengths = np.repeat(lengths, 3)
    if (lengths.shape != (3,) or not np.isfinite(fov_m)
            or not np.all(np.isfinite(lengths) & (lengths > 0) & (lengths < fov_m))):
        raise ValueError("Enter one phantom length or three XYZ lengths, each between zero and the nominal FOV.")
    x, y, z = map(float, lengths)
    return x, y, z


@dataclass(frozen=True)
class GradientEfficiencyStep:
    axis: str
    iteration: int
    current_t_per_m: float
    updated_t_per_m: float
    gradient_scale: float
    sequence_fov_m: float
    reconstruction_fov_m: float
    width: ProjectionWidth


@dataclass(frozen=True)
class GradientEfficiencyResult:
    status: Literal["completed", "failed"]
    steps: tuple[GradientEfficiencyStep, ...]
    proposed_full_scale_t_per_m: tuple[float, float, float] | None
    detail: str = ""


def run_gradient_efficiency_calibration(
    acquire: Callable[[pp.Sequence], tuple[ArrayLike, float | None, Literal["completed", "failed"]]],
    *,
    system: pp.Opts,
    initial_full_scale_t_per_m: tuple[float, float, float],
    known_length_m: float | tuple[float, float, float],
    axes: tuple[str, ...] = ("y",),
    n_iterations: int = 2,
    fov_m: float = 0.25,
    threshold_fraction: float = 0.02,
    noise_sigma: float = 5.0,
    on_measurement: Callable[[GradientEfficiencyStep, NDArray, NDArray, float], None] | None = None,
    **sequence_parameters,
) -> GradientEfficiencyResult:
    """Update working gradient scales while the acquisition controller stays fixed.

    The known phantom length is common to every selected axis or supplied in physical XYZ order.
    The callback returns complex [scan, sample] windows, effective dwell
    and terminal status. The measurement callback receives the step, position in metres,
    projection magnitude and effective dwell in seconds. Profile acceptance is separate.
    """
    initial = np.asarray(initial_full_scale_t_per_m, dtype=float)
    if initial.shape != (3,) or not np.all(np.isfinite(initial)) or np.any(initial <= 0):
        raise ValueError("Supply three positive, finite initial gradient full scales in T/m.")
    lengths_xyz = phantom_lengths_xyz(known_length_m, fov_m)
    if (not axes or any(axis not in ("x", "y", "z") for axis in axes)
            or len(set(axes)) != len(axes) or type(n_iterations) is not int or n_iterations < 1):
        raise ValueError("Choose distinct XYZ axes and at least one iteration.")
    if (not np.all(np.isfinite((threshold_fraction, noise_sigma)))
            or not 0 < threshold_fraction < 1 or noise_sigma < 0):
        raise ValueError("Invalid projection threshold inputs.")

    estimated = initial.copy()
    steps = []
    measured_axes = set()
    for axis in axes:
        index = "xyz".index(axis)
        for iteration in range(1, n_iterations + 1):
            current = float(estimated[index])
            gradient_scale = float(initial[index] / current)
            sequence_fov = fov_m / gradient_scale
            sequence = build_gradient_efficiency_projection(
                system=system, axis=axis, fov=sequence_fov, **sequence_parameters,
            )
            if sequence.definitions["ReadoutSamples"] < 16:
                raise ValueError("Calibration requires at least 16 readout samples.")
            samples, dwell_s, status = acquire(sequence)
            if status == "failed":
                return GradientEfficiencyResult("failed", tuple(steps), None)
            shape = (sequence.definitions["Scans"], sequence.definitions["ReadoutSamples"])
            if status != "completed" or dwell_s is None or np.shape(samples) != shape:
                raise ValueError("Gradient calibration requires complete ADC windows and effective dwell.")
            requested = sequence.definitions["DwellTime"]
            position, profile = _calibration_profile(samples, dwell_s, fov_m, requested)
            width = _measure_profile(position, profile, threshold_fraction, noise_sigma)
            updated = current
            if width.length_m is not None:
                updated = current * width.length_m / lengths_xyz[index]
                if not np.isfinite(updated) or updated <= 0:
                    raise ValueError("Estimated gradient full scale must be finite and positive.")
                estimated[index] = updated
                measured_axes.add(axis)
            step = GradientEfficiencyStep(
                axis, iteration, current, updated, gradient_scale, sequence_fov,
                fov_m * requested / dwell_s, width,
            )
            steps.append(step)
            if on_measurement is not None:
                on_measurement(step, position, profile, dwell_s)

    proposal = tuple(estimated.tolist()) if len(measured_axes) == len(axes) else None
    return GradientEfficiencyResult("completed", tuple(steps), proposal)
