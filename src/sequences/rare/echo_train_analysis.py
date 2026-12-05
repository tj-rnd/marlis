"""Analyze repeated echo trains and matched navigator readouts."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class EchoTrainAnalysis:
    time_s: NDArray[np.float64]
    echo_numbers: NDArray[np.int_]
    magnitude: NDArray[np.floating]
    phase_deg: NDArray[np.floating]
    center_magnitude: NDArray[np.floating]
    center_phase_deg: NDArray[np.floating]


@dataclass(frozen=True)
class NavigatorParityAnalysis:
    odd_echo_numbers: NDArray[np.int_]
    phase_deg: NDArray[np.float64]
    coherence: NDArray[np.float64]


def analyze_navigator_parity(data: ArrayLike, *, imaging_echo_count: int) -> NavigatorParityAnalysis:
    """Measure even minus odd phase of adjacent, equally encoded navigator echoes.

    The angle of the full-ADC complex inner product estimates a single phase
    per pair. Its normalized magnitude measures how well one complex factor
    relates the two profiles. Both outputs are indexed by repetition and pair.
    """
    samples = np.asarray(data)
    if (samples.ndim != 3 or 0 in samples.shape or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Navigator data must be finite and complex with axes [repetition, echo, sample].")
    echoes = samples.shape[1]
    if (type(imaging_echo_count) is not int or imaging_echo_count < 0 or imaging_echo_count % 2
            or imaging_echo_count >= echoes or (echoes - imaging_echo_count) % 2):
        raise ValueError("Navigator echoes must be complete adjacent odd–even pairs.")
    odd = samples[:, imaging_echo_count::2].astype(np.complex128)
    even = samples[:, imaging_echo_count + 1::2].astype(np.complex128)
    cross = np.sum(even * odd.conj(), axis=-1)
    norm = np.linalg.norm(odd, axis=-1) * np.linalg.norm(even, axis=-1)
    coherence = np.full(norm.shape, np.nan)
    np.divide(np.abs(cross), norm, out=coherence, where=norm > 0)
    return NavigatorParityAnalysis(
        odd_echo_numbers=np.arange(imaging_echo_count + 1, echoes, 2),
        phase_deg=np.where(np.abs(cross) > 0, np.angle(cross, deg=True), np.nan),
        coherence=np.minimum(coherence, 1.0),
    )


def analyze_echo_train(
    data: ArrayLike, *, dwell_s: float, center_samples: int = 5,
) -> EchoTrainAnalysis:
    """Analyze complex data with axes [repetition, echo, ADC sample]."""
    samples = np.asarray(data)
    if (samples.ndim != 3 or 0 in samples.shape or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Echo train data must be finite and complex with axes [repetition, echo, sample].")
    if not np.isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("Effective dwell must be positive and finite.")
    _, echoes, readout = samples.shape
    if type(center_samples) is not int or not 1 <= center_samples <= readout:
        raise ValueError("Center samples must be an integer within the ADC readout.")

    start = (readout - center_samples) // 2
    centers = samples[:, :, start:start + center_samples].mean(axis=-1)
    return EchoTrainAnalysis(
        time_s=(np.arange(readout) - (readout - 1) / 2) * dwell_s,
        echo_numbers=np.arange(1, echoes + 1),
        magnitude=np.abs(samples),
        phase_deg=np.angle(samples, deg=True),
        center_magnitude=np.abs(centers),
        center_phase_deg=np.angle(centers, deg=True),
    )
