"""Coordinate a Pulseq acquisition independently of its control system."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path
import re
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from pypulseq import Sequence

from control_system.interface import AdcWindow, Controller, RunOutcome, WindowCallback
from control_system.registry import create_controller
from run_settings import RunSettings, load_run_settings
from sequences.fid.fid import analyze_fid, build_fid

if TYPE_CHECKING:
    import mrd


@dataclass(frozen=True)
class MrdOutput:
    """Explicit MRD destination and metadata for a specialized workflow."""

    path: Path
    header: mrd.Header
    counters: Callable[[int], mrd.EncodingCounters] | None = None


@dataclass(frozen=True)
class Acquisition:
    windows: tuple[AdcWindow, ...]
    outcome: RunOutcome
    mrd_path: Path | None = None


def configured_mrd_path(sequence_name: str | None, settings: RunSettings) -> Path:
    """Create the configured directory and generate the base filename for one run."""
    if settings.data_dir is None or not settings.data_dir.is_absolute():
        raise ValueError("Set output.data_dir to a valid acquisition directory for MRD storage.")
    label = re.sub(r"[^a-zA-Z0-9_-]+", "_", sequence_name if isinstance(sequence_name, str) else "")
    label = label[:80].strip("_-") or "pulseq"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings.data_dir / f"{label}_{timestamp}.mrd"


def _configured_output(sequence: Sequence, settings: RunSettings) -> MrdOutput:
    import mrd

    run_id = str(uuid4())
    sequence_name = sequence.definitions.get("Name")
    header = mrd.Header(measurement_information=mrd.MeasurementInformationType(
        measurement_id=run_id,
        sequence_name=sequence_name if isinstance(sequence_name, str) else "pulseq",
        series_description=settings.experiment_name or None,
    ))
    return MrdOutput(configured_mrd_path(sequence_name, settings), header)


def run_acquisition(
    controller: Controller,
    sequence: Sequence,
    *,
    on_window: WindowCallback | None = None,
    settings: RunSettings | None = None,
    mrd_output: MrdOutput | None = None,
) -> Acquisition:
    """Acquire validated ADC windows, saving configured runs to one MRD file.

    Supply settings for automatic output or mrd_output for custom metadata
    and destination. Calls without either argument keep windows in memory.
    """
    counts = []
    for block_id in sequence.block_events:
        adc = sequence.get_block(block_id).adc
        if adc is not None:
            counts.append(int(adc.num_samples))
    if not counts:
        raise ValueError("The sequence must contain an ADC event.")

    if settings is not None:
        if mrd_output is not None:
            raise ValueError("Use either run settings or an explicit MRD output.")
        mrd_output = _configured_output(sequence, settings)
    counters_for = mrd_output.counters if mrd_output is not None else None
    windows: list[AdcWindow] = []

    with ExitStack() as stack:
        writer = None
        mrd_path = None
        if mrd_output is not None:
            from mrd_io import MrdWriter

            mrd_path = mrd_output.path
            for suffix in count(2):
                try:
                    writer = stack.enter_context(MrdWriter(mrd_path, mrd_output.header, expected_windows=len(counts)))
                    break
                except FileExistsError as error:
                    if settings is None or error.filename is None or Path(error.filename) != mrd_path:
                        raise
                    mrd_path = mrd_output.path.with_stem(f"{mrd_output.path.stem}_{suffix}")

        def receive(window: AdcWindow) -> None:
            index = len(windows)
            if index >= len(counts) or window.index != index:
                raise ValueError(f"Unexpected ADC window index {window.index}, expected {index}.")
            samples = np.asarray(window.samples)
            if samples.shape != (counts[index],) or not np.iscomplexobj(samples):
                raise ValueError(f"ADC window {index} has the wrong shape or sample type.")
            if not np.all(np.isfinite(samples)) or not np.isfinite(window.dwell_s) or window.dwell_s <= 0:
                raise ValueError(f"ADC window {index} has invalid samples or dwell.")
            samples = samples.copy()
            samples.setflags(write=False)
            if writer is not None:
                counters = counters_for(index) if counters_for is not None else None
                writer.append_window(index, samples[np.newaxis, :], dwell_s=window.dwell_s, counters=counters)
            checked = AdcWindow(index, samples, window.dwell_s)
            windows.append(checked)
            if on_window is not None:
                on_window(checked)

        outcome = controller.run(controller.prepare(sequence), receive)
        if outcome.status == "completed" and len(windows) != len(counts):
            outcome = RunOutcome("failed", f"Received {len(windows)} of {len(counts)} expected ADC windows.")
        if writer is not None:
            writer.finish(outcome.status)
    return Acquisition(tuple(windows), outcome, mrd_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare or execute the QA single-pulse FID.")
    parser.add_argument("--config", type=Path, help="General run configuration (default: config/run.toml).")
    parser.add_argument("--controller", help="Override the configured controller for this invocation.")
    parser.add_argument("--settings", type=Path, help="Controller-specific settings file.")
    parser.add_argument("--scanner-profile", type=Path, help="Physical calibration file for the scanner.")
    parser.add_argument("--mode", choices=("prepare", "run"), default="prepare")
    args = parser.parse_args()
    try:
        run_settings = load_run_settings(args.config)
        controller_name = run_settings.controller if args.controller is None else args.controller
        controller = create_controller(controller_name, args.settings, scanner_profile=args.scanner_profile)
        sequence = build_fid(system=controller.system)
        if args.mode == "prepare":
            controller.prepare(sequence)
            print(f"FID prepared offline using {controller_name}.")
            return 0
        result = run_acquisition(controller, sequence, settings=run_settings)
        print(f"MRD saved to {result.mrd_path}.", flush=True)
        if result.outcome.status != "completed":
            raise ValueError(result.outcome.detail)
        dwell_s = result.windows[0].dwell_s
        if any(window.dwell_s != dwell_s for window in result.windows):
            raise ValueError("FID analysis requires a common effective dwell.")
        analysis = analyze_fid(np.stack([window.samples for window in result.windows]), dwell_s=dwell_s)
        print(f"FID complete using {controller_name}: {len(result.windows)} window(s), "
              f"{dwell_s * 1e6:.6g} µs dwell, "
              f"FWHM {analysis.fwhm_hz:.6g} Hz.")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
