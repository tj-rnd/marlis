"""Nominal diffusion weighting of the programmed primary spin-echo pathway."""

import numpy as np
from numpy.typing import NDArray
import pypulseq as pp


def diffusion_b_matrices(
    sequence: pp.Sequence, echo_times_s: NDArray, refocusing_times_s: NDArray,
) -> NDArray[np.float64]:
    """Integrate b = integral(q qᵀ dt), in physical XYZ and s/mm².

    Include programmed imaging and diffusion gradients through each echo.
    Use ideal refocusing at the RF centers. Acquisition shims and physical
    gradient response are outside the model.
    """
    waves = sequence.waveforms(time_range=[0, float(echo_times_s[-1])])
    knots = np.unique(np.concatenate(([0], echo_times_s, refocusing_times_s,
                                     *[wave[0] for wave in waves if wave.size])))
    knots = knots[(knots >= 0) & (knots <= echo_times_s[-1])]
    nodes, weights = np.polynomial.legendre.leggauss(3)
    q = np.zeros(3)
    b = np.zeros((3, 3))
    result = []
    for start, end in zip(knots[:-1], knots[1:]):
        duration = end - start
        sign = (-1) ** np.count_nonzero(refocusing_times_s <= start + 1e-12)
        gradient = np.array([
            np.interp((start, end), wave[0], wave[1], left=0, right=0) if wave.size else (0, 0)
            for wave in waves
        ]) * sign * 2 * np.pi
        slope = (gradient[:, 1] - gradient[:, 0]) / duration
        t = (nodes + 1) * duration / 2
        moment = q[:, None] + gradient[:, :1] * t + slope[:, None] * t * t / 2
        b += (moment * weights) @ moment.T * duration / 2 / 1e6
        q += gradient[:, 0] * duration + slope * duration * duration / 2
        if np.any(np.isclose(end, echo_times_s, rtol=0, atol=1e-12)):
            result.append(b.copy())
    matrices = np.asarray(result)
    if matrices.shape != (len(echo_times_s), 3, 3) or not np.all(np.isfinite(matrices)):
        raise ValueError("Could not calculate a finite b-matrix for every imaging echo.")
    return matrices


def preparation_b_value(amplitude_mt_per_m: float, flat_s: float, ramp_s: float,
                        separation_s: float, gamma_hz_per_t: float) -> float:
    """Integrate the two ideal trapezoids separately from image encoding."""
    if not np.all(np.isfinite((amplitude_mt_per_m, flat_s, ramp_s, separation_s, gamma_hz_per_t))):
        raise ValueError("Diffusion inputs must be finite.")
    if min(amplitude_mt_per_m, flat_s) < 0 or min(ramp_s, gamma_hz_per_t) <= 0:
        raise ValueError("Diffusion amplitude and flat time must be nonnegative and ramp time and gamma positive.")
    gap = separation_s - (flat_s + 2 * ramp_s)
    if gap < 0:
        raise ValueError("Diffusion separation must cover one complete lobe.")
    segments = ((ramp_s, 0, 1), (flat_s, 1, 1), (ramp_s, 1, 0), (gap, 0, 0),
                (ramp_s, 0, -1), (flat_s, -1, -1), (ramp_s, -1, 0))
    q = integral = 0.0
    for duration, start, end in segments:
        if duration == 0:
            continue
        slope = (end - start) / duration
        integral += (q * q * duration + q * start * duration**2
                     + (start * start + q * slope) * duration**3 / 3
                     + start * slope * duration**4 / 4 + slope * slope * duration**5 / 20)
        q += (start + end) * duration / 2
    gradient_rad = 2 * np.pi * gamma_hz_per_t * amplitude_mt_per_m * 1e-3
    return float(gradient_rad**2 * integral / 1e6)
