"""Generate deterministic synthetic ADC windows without hardware."""

from dataclasses import dataclass

import numpy as np
from pypulseq import Opts, Sequence

from control_system.interface import AdcWindow, RunOutcome, WindowCallback


@dataclass(frozen=True)
class PreparedExample:
    windows: tuple[tuple[int, float], ...]


class ExampleAdapter:
    @property
    def system(self) -> Opts:
        return Opts(
            rf_dead_time=15e-6,
            rf_raster_time=1e-6,
            adc_raster_time=100e-9,
            block_duration_raster=1e-6,
        )

    def prepare(self, sequence: Sequence) -> PreparedExample:
        valid, errors = sequence.check_timing()
        if not valid:
            raise ValueError(f"Invalid Pulseq timing: {errors}")
        windows = []
        for block_id in sequence.block_events:
            adc = sequence.get_block(block_id).adc
            if adc is not None:
                windows.append((int(adc.num_samples), float(adc.dwell)))
        if not windows:
            raise ValueError("The sequence must contain an ADC event.")
        return PreparedExample(tuple(windows))

    def run(self, prepared: object, on_window: WindowCallback) -> RunOutcome:
        if not isinstance(prepared, PreparedExample):
            raise TypeError("Prepare the sequence with ExampleAdapter first.")
        for index, (count, dwell_s) in enumerate(prepared.windows):
            time_s = (np.arange(count) + 0.5) * dwell_s
            samples = np.exp((-1 / 0.012 + 2j * np.pi * 200) * time_s)
            on_window(AdcWindow(index, samples, dwell_s))
        return RunOutcome("completed")
