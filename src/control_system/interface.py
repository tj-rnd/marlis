"""Interface for a single-channel Pulseq acquisition."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from pypulseq import Opts, Sequence


@dataclass(frozen=True)
class AdcWindow:
    """One complete window in Pulseq ADC order, at the useful sample rate."""

    index: int
    samples: NDArray[np.complexfloating]
    dwell_s: float


@dataclass(frozen=True)
class RunOutcome:
    """Terminal state and the effective receive frequency, when available.

    Complete windows can precede a failed outcome. A frequency in Hz is
    reported for completed acquisitions when the controller can determine it.
    """

    status: Literal["completed", "failed"]
    detail: str = ""
    effective_rx_frequency_hz: float | None = None


WindowCallback = Callable[[AdcWindow], None]


class Controller(Protocol):
    @property
    def system(self) -> Opts:
        """Return the configured Pulseq timing and limits."""

    def prepare(self, sequence: Sequence) -> object:
        """Validate and prepare a sequence offline."""

    def run(self, prepared: object, on_window: WindowCallback) -> RunOutcome:
        """Execute an adapter-owned preparation and emit each complete ADC window."""
