"""Optional cooperative control for one workflow and its acquisitions."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event, Lock


STOPPED_BY_USER = "Acquisition stopped by user"


@dataclass(frozen=True)
class SequenceTiming:
    duration_s: float
    adc_end_s: tuple[float, ...]


class RunControl:
    def __init__(self):
        self._requested = Event()
        self._lock = Lock()
        self._interrupt: Callable[[], None] | None = None
        self.stop_error: str | None = None
        self.stop_confirmed = False

    @property
    def requested(self) -> bool:
        return self._requested.is_set()

    def request(self) -> None:
        with self._lock:
            if not self.requested:
                self._requested.set()
                if self._interrupt is not None:
                    self._interrupt()

    def begin(self, interrupt: Callable[[], None]) -> bool:
        with self._lock:
            if self.requested:
                return False
            self._interrupt = interrupt
            return True

    def end(self) -> bool:
        with self._lock:
            self._interrupt = None
            return self.requested
