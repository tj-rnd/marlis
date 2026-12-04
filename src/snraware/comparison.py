"""Aligned image stages for a single SNRAware comparison."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from .processing import SnrawareQC


@dataclass(frozen=True)
class SnrawareComparison:
    image: NDArray
    qc: tuple[tuple[str, SnrawareQC], ...]
    raw: NDArray | None = None
    q_corrected: NDArray | None = None

    @cached_property
    def map_peak(self) -> float:
        """Return the largest finite positive map value across displayed stages."""
        return max(float(np.max(stage, initial=0, where=np.isfinite(stage)))
                   for stage in (self.raw, self.q_corrected, self.image) if stage is not None)
