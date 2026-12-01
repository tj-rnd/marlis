"""Plot each external Pulseq ADC window and its spectrum."""

from pathlib import Path
from time import monotonic

import numpy as np

from control_system.interface import AdcWindow
from mrd_io.workflows.pulseq_file_mrd import PulseqFilePlan, run_pulseq_file_mrd

from .workflows import Curve, Execution, Progress, ResultView, RunResult, Values, WindowSeries
from .workflows import _sampling_values, _save_run


def pulseq_window_series(
    plan: PulseqFilePlan, windows: tuple[AdcWindow, ...],
) -> WindowSeries:
    """Keep all received windows and calculate the FFT only for the selected one."""
    detail = f"{plan.source_name} · {len(windows)} / {plan.total_windows} ADC windows"

    def at(index: int) -> tuple[str, ResultView]:
        window = windows[index]
        scan, adc = divmod(window.index, plan.windows_per_scan)
        label = f"Scan {scan + 1} · ADC {adc + 1} · Block {plan.block_ids[adc]}"
        labels = plan.labels[adc]
        if labels:
            label += " · " + ", ".join(f"{name}={value}" for name, value in labels.items())
        count = len(window.samples)
        time_ms = (np.arange(count) + 0.5) * window.dwell_s * 1e3
        frequency_khz = np.fft.fftshift(np.fft.fftfreq(count, d=window.dwell_s)) * 1e-3
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(window.samples)))
        curves = (
            Curve("ADC signal", "Time from ADC window start (ms)", "Signal (nominal mV)",
                  time_ms, window.samples, fixed_units=True),
            Curve("FFT of this window", "Frequency offset (kHz)", "FFT magnitude (nominal mV)",
                  frequency_khz, spectrum, fixed_units=True),
        )
        return label, ResultView(curves, detail, _sampling_values(window.dwell_s, count))

    return WindowSeries(len(windows), at)


def external_scan_count(values: Values) -> int:
    return int(values["n_scans"])


def run_external_file(execution: Execution, values: Values) -> RunResult:
    source = Path(values["seq_file"])
    scans = external_scan_count(values)
    windows: list[AdcWindow] = []
    next_refresh = 0.

    def receive(window: AdcWindow, plan: PulseqFilePlan) -> None:
        nonlocal next_refresh
        windows.append(window)
        now = monotonic()
        if now >= next_refresh:
            total = plan.total_windows
            execution.report(Progress(
                f"Receiving {plan.source_name} · {len(windows)} of {total} ADC windows",
                len(windows), total, window_series=pulseq_window_series(plan, tuple(windows)),
            ))
            next_refresh = now + 0.5

    path, result = _save_run(
        execution, f"pulseq_file_{source.stem}",
        lambda path: run_pulseq_file_mrd(execution.controller, path, source=source, scans=scans, on_window=receive),
    )
    if result.status != "completed":
        if result.windows:
            total = result.plan.total_windows
            execution.report(Progress(
                f"Received {len(result.windows)} of {total} ADC windows",
                len(result.windows), total, window_series=pulseq_window_series(result.plan, result.windows),
            ))
        raise RuntimeError(f"{result.detail or 'External Pulseq run incomplete.'} Saved MRD: {path}")
    series = pulseq_window_series(result.plan, result.windows)
    _, view = series.at(series.count - 1)
    return RunResult(view, path.name, window_series=series)
