"""Data for comparing an acquisition with its SNRAware result."""

from dataclasses import dataclass

from numpy.typing import NDArray

from .processing import SnrawareQC


@dataclass(frozen=True)
class SnrawareComparison:
    image: NDArray
    qc: tuple[tuple[str, SnrawareQC], ...]
