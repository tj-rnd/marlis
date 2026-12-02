"""Aligned image stages for a single SNRAware comparison."""

from dataclasses import dataclass

from numpy.typing import NDArray

from .processing import SnrawareQC


@dataclass(frozen=True)
class SnrawareComparison:
    image: NDArray
    qc: tuple[tuple[str, SnrawareQC], ...]
    raw: NDArray | None = None
    q_corrected: NDArray | None = None
