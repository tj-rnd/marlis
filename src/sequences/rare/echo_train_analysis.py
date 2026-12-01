"""Analyze repeated echo trains using the ADC center of each echo."""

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
