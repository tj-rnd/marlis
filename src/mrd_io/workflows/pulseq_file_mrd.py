"""Acquire repeated scans of one Pulseq file and preserve the raw ADC windows."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path, PureWindowsPath
import re
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

import mrd
import numpy as np

from acquisition_run import run_acquisition
from control_system.interface import AdcWindow, Controller
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from sequences.external.pulseq_file import load_external_sequence


_SEQUENCE_NAME = "pulseq_file"
_METADATA = "qa.pulseq_file.v1"
_MAX_COUNTER = (1 << 32) - 1
_LABEL_COUNTERS = {
    "LIN": "kspace_encode_step_1",
    "PAR": "kspace_encode_step_2",
    "SLC": "slice",
    "SEG": "segment",
}


@dataclass(frozen=True)
class PulseqFilePlan:
    """The planned scans and the ordered ADC events for one complete scan."""

    source_name: str
    source_sha256: str
    scans: int
    duration_s: float
    block_ids: tuple[int, ...]
    sample_counts: tuple[int, ...]
    requested_dwell_s: tuple[float, ...]
    labels: tuple[Mapping[str, int], ...]
    adc_start_s: tuple[float, ...]

    @property
    def windows_per_scan(self) -> int:
        return len(self.block_ids)

    @property
    def total_windows(self) -> int:
        return self.scans * self.windows_per_scan


@dataclass(frozen=True)
class PulseqFileResult:
    plan: PulseqFilePlan
    windows: tuple[AdcWindow, ...]
    status: Literal["completed", "failed", "unclosed"]
    path: Path | None
    detail: str = ""

    @property
    def source_name(self) -> str:
        return self.plan.source_name

    @property
    def scans(self) -> int:
        return self.plan.scans

    @property
    def windows_per_scan(self) -> int:
        return self.plan.windows_per_scan

    @property
    def block_ids(self) -> tuple[int, ...]:
        return self.plan.block_ids

    @property
    def labels(self) -> tuple[Mapping[str, int], ...]:
        return self.plan.labels


def _counters(plan: PulseqFilePlan, scan: int, adc: int) -> mrd.EncodingCounters:
    labels = {
        counter: value
        for label, counter in _LABEL_COUNTERS.items()
        if (value := plan.labels[adc].get(label)) is not None and 0 <= value <= _MAX_COUNTER
    }
    return mrd.EncodingCounters(repetition=scan, user=[adc, plan.block_ids[adc]], **labels)


def _plan_metadata(plan: PulseqFilePlan) -> str:
    events = [
        {"block_id": block, "samples": samples, "dwell_s": dwell, "labels": dict(labels), "start_s": start}
        for block, samples, dwell, labels, start in zip(
            plan.block_ids, plan.sample_counts, plan.requested_dwell_s, plan.labels, plan.adc_start_s, strict=True,
        )
    ]
    return json.dumps({
        "source_name": plan.source_name,
        "source_sha256": plan.source_sha256,
        "scans": plan.scans,
        "duration_s": plan.duration_s,
        "adc_events": events,
    }, allow_nan=False, separators=(",", ":"))


def _read_plan(metadata: str) -> PulseqFilePlan:
    def finite_number(value) -> bool:
        return type(value) in (int, float) and isfinite(value)

    try:
        record = json.loads(metadata)
        events = record["adc_events"]
        name, digest, scans, duration = (record[key] for key in ("source_name", "source_sha256", "scans", "duration_s"))
        if (type(name) is not str or PureWindowsPath(name).name != name or not name.lower().endswith(".seq")
                or type(digest) is not str or re.fullmatch("[a-f0-9]{64}", digest) is None
                or type(scans) is not int or not 1 <= scans <= _MAX_COUNTER
                or not finite_number(duration) or duration <= 0 or type(events) is not list
                or not 1 <= scans * len(events) <= _MAX_COUNTER):
            raise ValueError
        blocks, counts, dwells, all_labels, starts = [], [], [], [], []
        for adc in events:
            block, samples, dwell, labels, start = (
                adc[key] for key in ("block_id", "samples", "dwell_s", "labels", "start_s")
            )
            if (type(block) is not int or not 1 <= block <= _MAX_COUNTER
                    or type(samples) is not int or samples < 1 or not finite_number(dwell) or dwell <= 0
                    or not finite_number(start) or not 0 <= start < duration or (starts and start < starts[-1])
                    or type(labels) is not dict or any(type(value) is not int for value in labels.values())):
                raise ValueError
            blocks.append(block)
            counts.append(samples)
            dwells.append(float(dwell))
            all_labels.append(MappingProxyType(labels))
            starts.append(float(start))
        return PulseqFilePlan(
            name, digest, scans, float(duration), tuple(blocks), tuple(counts), tuple(dwells), tuple(all_labels),
            tuple(starts),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid external Pulseq MRD metadata.") from error


def run_pulseq_file_mrd(
    controller: Controller, path: str | Path, *, source: str | Path, scans: int,
    on_window: Callable[[AdcWindow, PulseqFilePlan], None] | None = None,
) -> PulseqFileResult:
    """Execute the entire file once per scan, storing all scans in the same MRD."""
    if type(scans) is not int or not 1 <= scans <= _MAX_COUNTER:
        raise ValueError("Scans must be a positive integer within the MRD counter range.")
    sequence = load_external_sequence(source, system=controller.system)
    events = sequence.adc_windows
    plan = PulseqFilePlan(
        sequence.source_name, sequence.source_sha256, scans, float(sum(sequence.block_durations.values())),
        tuple(event.block_id for event in events), tuple(event.samples for event in events),
        tuple(event.dwell_s for event in events), tuple(MappingProxyType(dict(event.labels)) for event in events),
        tuple(event.start_s for event in events),
    )
    metadata = _plan_metadata(plan)
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=_SEQUENCE_NAME, series_description=plan.source_name,
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=metadata),
        ]),
    )
    detail = ""
    with MrdWriter(path, header, expected_windows=plan.total_windows) as writer:
        for scan in range(scans):
            def receive(window: AdcWindow) -> None:
                index = scan * plan.windows_per_scan + window.index
                writer.append_window(
                    index, window.samples[np.newaxis, :], dwell_s=window.dwell_s,
                    counters=_counters(plan, scan, window.index),
                )
                if on_window is not None:
                    on_window(AdcWindow(index, window.samples, window.dwell_s), plan)

            acquired = run_acquisition(controller, sequence, on_window=receive)
            if acquired.outcome.status != "completed":
                reason = acquired.outcome.detail or "Acquisition interrupted."
                detail = f"Scan {scan + 1} of {scans}: {reason}"
                writer.finish("failed")
                break
        else:
            writer.finish("completed")
    result = read_pulseq_file_mrd(path)
    return replace(result, detail=detail) if detail else result


def read_pulseq_file_mrd(path: str | Path | MrdRun) -> PulseqFileResult:
    """Read the planned ADC events and all whole windows, including failed scans."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != _SEQUENCE_NAME:
        raise ValueError("This MRD does not identify an external Pulseq file acquisition.")
    params = run.header.user_parameters
    records = [] if params is None else [
        item.value for item in params.user_parameter_string if item.name == _METADATA
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous external Pulseq MRD metadata.")
    plan = _read_plan(records[0])
    received = len(run.acquisitions)
    if received > plan.total_windows or (run.status == "completed" and received != plan.total_windows):
        raise ValueError("Unexpected external Pulseq ADC window count.")
    windows = []
    for index, acquisition in enumerate(run.acquisitions):
        scan, local = divmod(index, plan.windows_per_scan)
        if (acquisition.head.idx != _counters(plan, scan, local)
                or acquisition.data.shape != (1, plan.sample_counts[local])):
            raise ValueError("An external Pulseq ADC window has invalid counters or sample count.")
        samples = acquisition.data[0].view()
        samples.setflags(write=False)
        windows.append(AdcWindow(index, samples, effective_dwell_s(acquisition)))
    detail = "" if run.status == "completed" else f"Received {received} of {plan.total_windows} ADC windows."
    source_path = None if isinstance(path, MrdRun) else Path(path)
    return PulseqFileResult(plan, tuple(windows), run.status, source_path, detail)
