"""Observe acquisition timing and honor stop requests across workflow steps."""

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Literal

from control_system.interface import RunOutcome
from control_system.run_control import RunControl, SequenceTiming


@dataclass(frozen=True)
class TimingUpdate:
    duration_s: float
    expected_end: float | None = None
    pending_s: float = 0.0
    routine: bool = False
    elapsed_before_s: float | None = None
    active_since: float | None = None

    def elapsed_s(self, now: float) -> float | None:
        if self.elapsed_before_s is None:
            return None
        active_s = now - self.active_since if self.active_since is not None else 0.0
        return self.elapsed_before_s + active_s

    def remaining_s(self, now: float) -> float:
        return self.pending_s + (max(0.0, self.expected_end - now) if self.expected_end is not None else 0.0)


_AcquisitionPhase = Literal["preparing", "starting", "running", "processing", "ended"]


@dataclass(frozen=True)
class AcquisitionTiming:
    """Timing for the current acquisition and completed preparation and scan intervals."""

    index: int
    phase: _AcquisitionPhase
    started_at: float | None = None
    expected_end: float | None = None
    preparation_s: tuple[float, ...] = ()
    elapsed_s: tuple[float, ...] = ()
    total: int = 1


class RunTiming:
    """Track timed programs of equal nominal duration within one workflow."""

    def __init__(self, report, acquisitions: int = 1, *,
                 report_acquisition: Callable[[AcquisitionTiming], None] | None = None):
        self._report = report
        self._acquisitions = acquisitions
        self._report_acquisition = report_acquisition
        self._completed = 0
        self._elapsed_s: float | None = None
        self._active_since: float | None = None
        self._preparation_s: tuple[float, ...] = ()
        self._acquisition_elapsed_s: tuple[float, ...] = ()

    def preparing(self, now: float) -> None:
        self._report_stage("preparing", started_at=now)

    def prepared(self, seconds: float) -> None:
        if self._report_acquisition is not None:
            self._preparation_s += (seconds,)
            self._report_stage("starting")

    def preparation_failed(self, started_at: float) -> None:
        if self._report_acquisition is not None:
            self._preparation_s += (monotonic() - started_at,)
            self._report_stage("ended")

    def stopped_before_run(self) -> None:
        self._report_stage("ended")

    def start(self, timing: SequenceTiming) -> None:
        self._update(timing)

    def uploaded(self, timing: SequenceTiming, now: float) -> None:
        if self._active_since is not None:
            return
        if self._elapsed_s is None:
            self._elapsed_s = 0.0
        self._active_since = now
        self._update(timing, now + timing.duration_s)

    def window(self, timing: SequenceTiming, index: int, now: float) -> None:
        if self._active_since is None:
            # TX streaming can report its first window before the final upload.
            if self._elapsed_s is None:
                self._elapsed_s = 0.0
            self._active_since = now
        end = now + max(0.0, timing.duration_s - timing.adc_end_s[index])
        self._update(timing, end)

    def finish(self, timing: SequenceTiming, now: float, *, completed: bool) -> None:
        if self._elapsed_s is not None and self._active_since is not None:
            elapsed = now - self._active_since
            self._elapsed_s += elapsed
            self._active_since = None
            if self._report_acquisition is not None:
                self._acquisition_elapsed_s += (elapsed,)
        self._report_stage("processing" if completed else "ended")
        if completed:
            self._completed += 1
        if completed and self._completed < self._acquisitions:
            self._update(timing)
        else:
            self._report(TimingUpdate(
                timing.duration_s * self._acquisitions, routine=self._acquisitions > 1,
                elapsed_before_s=self._elapsed_s,
            ))

    def _update(self, timing: SequenceTiming, expected_end: float | None = None) -> None:
        pending = self._acquisitions - self._completed
        if expected_end is not None:
            pending -= 1
        self._report(TimingUpdate(
            timing.duration_s * self._acquisitions, expected_end,
            timing.duration_s * max(0, pending), self._acquisitions > 1,
            elapsed_before_s=self._elapsed_s, active_since=self._active_since,
        ))
        if expected_end is not None and self._active_since is not None:
            self._report_stage("running", started_at=self._active_since, expected_end=expected_end)

    def _report_stage(self, phase: _AcquisitionPhase, *, started_at: float | None = None,
                      expected_end: float | None = None) -> None:
        if self._report_acquisition is not None:
            self._report_acquisition(AcquisitionTiming(
                index=self._completed, phase=phase, started_at=started_at, expected_end=expected_end,
                preparation_s=self._preparation_s, elapsed_s=self._acquisition_elapsed_s,
                total=self._acquisitions,
            ))


class RunController:
    def __init__(self, controller, control: RunControl, run_timing: RunTiming, on_first_window, report_preparation):
        self._controller = controller
        self._control = control
        self._run_timing = run_timing
        self._on_first_window = on_first_window
        self._report_preparation = report_preparation
        self._timing: SequenceTiming | None = None

    @property
    def system(self):
        return self._controller.system

    @property
    def rf_full_scale_hz(self):
        return self._controller.rf_full_scale_hz

    def prepare(self, sequence):
        if self._control.requested:
            return None
        started = monotonic()
        self._run_timing.preparing(started)
        try:
            prepared = self._controller.prepare(sequence)
            preparation_s = monotonic() - started
            self._report_preparation(preparation_s)
            self._timing = getattr(prepared, "timing", None)
            if self._timing is None:
                self._timing = SequenceTiming(sequence.duration()[0], ())
        except Exception:
            self._run_timing.preparation_failed(started)
            raise
        self._run_timing.prepared(preparation_s)
        return prepared

    def run(self, prepared, on_window):
        if self._control.requested:
            self._run_timing.stopped_before_run()
            return RunOutcome("failed", "Acquisition stopped before sending instructions.")
        timing = self._timing
        next_update = 0.0
        if timing is not None:
            self._run_timing.start(timing)

        def receive(window):
            nonlocal next_update
            if timing is not None and 0 <= window.index < len(timing.adc_end_s):
                now = monotonic()
                if now >= next_update or window.index == len(timing.adc_end_s) - 1:
                    self._run_timing.window(timing, window.index, now)
                    next_update = now + 0.5
            on_window(window)
            if window.index == 0:
                self._on_first_window()

        def uploaded(_seconds=0.0):
            if timing is not None:
                self._run_timing.uploaded(timing, monotonic())

        completed = False
        try:
            run_controlled = getattr(self._controller, "run_controlled", None)
            if run_controlled is not None:
                outcome = run_controlled(
                    prepared, receive, self._control,
                    on_upload=uploaded,
                )
            else:
                uploaded()
                outcome = self._controller.run(prepared, receive)
            completed = outcome.status == "completed"
            return outcome
        finally:
            if timing is not None:
                self._run_timing.finish(timing, monotonic(), completed=completed)
