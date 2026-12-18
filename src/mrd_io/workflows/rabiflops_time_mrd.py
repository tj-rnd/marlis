"""Store a fixed-amplitude Rabiflops duration sweep and analyze the saved data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import isclose, isfinite
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import NDArray

from acquisition_run import MrdOutput, run_acquisition
from control_system.interface import Controller, RunOutcome, WindowCallback
from mrd_io import MrdRun, effective_dwell_s, read_mrd
from sequences.rabiflops_time import RabiflopsTimeAnalysis, RabiflopsTimePlan, analyze_rabiflops_time


_KEYS = {False: "rabiflops_time", True: "spin_echo_rabiflops_time"}
_METADATA = "qa.rabiflops_time.v1"


@dataclass(frozen=True)
class RabiflopsTimeMetadata:
    """Acquisition layout and fitting settings archived with a duration sweep."""

    durations_s: NDArray[np.float64]
    n_scans: int
    amplitude_percent: float
    echo: bool
    n_samples: int
    integration_width_hz: float
    phase_width_hz: float
    exclude_last: int
    refocusing_ratio: float


@dataclass(frozen=True)
class StoredRabiflopsTime:
    path: Path
    outcome: RunOutcome
    analysis: RabiflopsTimeAnalysis | None


def _validate_analysis_settings(n_points, integration_width_hz, phase_width_hz, exclude_last):
    widths = (integration_width_hz, phase_width_hz)
    if not all(type(value) in (float, int) and isfinite(value) and value > 0 for value in widths):
        raise ValueError("Phase and integration widths must be finite and positive.")
    if type(exclude_last) is not int or not 0 <= exclude_last < n_points:
        raise ValueError("Exclusion count must leave at least one measured duration.")


def run_rabiflops_time_mrd(
    controller: Controller,
    path: str | Path,
    *,
    plan: RabiflopsTimePlan,
    on_window: WindowCallback | None = None,
    integration_width_hz: float = 5000.0,
    phase_width_hz: float = 50_000.0,
    exclude_last: int = 0,
) -> StoredRabiflopsTime:
    """Archive ADC windows in [duration, scan] order and analyze the reopened run."""
    _validate_analysis_settings(len(plan.durations_s), integration_width_hz, phase_width_hz, exclude_last)
    sequence = plan.build()
    definitions = sequence.definitions
    name = _KEYS[plan.echo]
    n_samples = int(definitions["ReadoutSamples"])
    readout_sizes = (
        adc.num_samples for index in sequence.block_events
        if (adc := sequence.get_block(index).adc) is not None
    )
    if list(readout_sizes) != [n_samples] * (len(plan.durations_s) * plan.n_scans):
        raise ValueError("The duration sweep layout does not match the Pulseq ADC events.")

    metadata = {
        "durations_s": plan.durations_s.tolist(),
        "n_scans": plan.n_scans,
        "n_dummies": plan.n_dummies,
        "n_samples": n_samples,
        "requested_dwell_s": float(definitions["DwellTime"]),
        "amplitude_percent": plan.amplitude_percent,
        "rf_full_scale_hz": plan.rf_full_scale_hz,
        "integration_width_hz": integration_width_hz,
        "phase_width_hz": phase_width_hz,
        "exclude_last": exclude_last,
    }
    if plan.echo:
        metadata["refocusing_ratio"] = definitions["RefocusingRatio"]
        metadata["refocusing_durations_s"] = definitions["RFRefocusingDurations"].tolist()
        metadata["refocusing_amplitude_percent"] = definitions["RFRefocusingAmplitudePercent"]

    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=name,
        ),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[definitions["TR"] * 1000],
            t_e=[definitions["TE"] * 1000] if plan.echo else None,
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )

    def counters(index: int) -> mrd.EncodingCounters:
        point, scan = divmod(index, plan.n_scans)
        return mrd.EncodingCounters(set=point, repetition=scan)

    path = Path(path)
    output = MrdOutput(path, header, counters)
    result = run_acquisition(controller, sequence, on_window=on_window, mrd_output=output)
    return StoredRabiflopsTime(path, result.outcome, analyze_rabiflops_time_mrd(path))


def rabiflops_time_metadata(run: MrdRun) -> RabiflopsTimeMetadata:
    """Read the actual duration points and verify saved ADC grouping."""
    info = run.header.measurement_information
    if info is None or info.sequence_name not in _KEYS.values() or not info.measurement_id:
        raise ValueError("This MRD does not identify a Rabiflops time sweep.")
    echo = info.sequence_name == _KEYS[True]
    params = run.header.user_parameters
    records = [] if params is None else [
        entry.value for entry in params.user_parameter_string if entry.name == _METADATA
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous Rabiflops time sweep metadata.")
    try:
        metadata = json.loads(records[0])
        durations_s = np.asarray(metadata["durations_s"])
        scans = metadata["n_scans"]
        n_samples = metadata["n_samples"]
        amplitude = metadata["amplitude_percent"]
        integration_width = metadata["integration_width_hz"]
        phase_width = metadata["phase_width_hz"]
        exclude_last = metadata["exclude_last"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid Rabiflops time sweep metadata.") from error
    if (durations_s.ndim != 1 or durations_s.size < 2 or durations_s.dtype.kind not in "fiu"
            or not np.all(np.isfinite(durations_s) & (durations_s > 0))
            or not np.all(durations_s[1:] > durations_s[:-1])
            or type(scans) is not int or scans < 1 or type(n_samples) is not int or n_samples < 1
            or type(amplitude) not in (int, float) or not 0 < amplitude <= 100):
        raise ValueError("Invalid Rabiflops time sweep dimensions, durations or amplitude.")
    refocusing_ratio = metadata.get("refocusing_ratio", 2.0) if echo else 2.0
    if type(refocusing_ratio) not in (int, float) or not isfinite(refocusing_ratio) or refocusing_ratio <= 0:
        raise ValueError("Invalid Rabiflops time sweep refocusing ratio.")
    if echo:
        refocus_s = np.asarray(metadata.get("refocusing_durations_s"))
        refocus_percent = metadata.get("refocusing_amplitude_percent")
        if np.array_equal(refocus_s, 2 * durations_s):
            duration_ratio = 2
        elif np.array_equal(refocus_s, durations_s):
            duration_ratio = 1
        else:
            raise ValueError("Invalid Rabiflops time sweep refocusing durations.")
        expected_percent = amplitude * (refocusing_ratio / duration_ratio)
        if (type(refocus_percent) not in (int, float) or not 0 < refocus_percent <= 100
                or not isclose(refocus_percent, expected_percent, rel_tol=1e-12)):
            raise ValueError("Invalid Rabiflops time sweep refocusing amplitude.")
    _validate_analysis_settings(len(durations_s), integration_width, phase_width, exclude_last)
    count = len(run.acquisitions)
    expected = len(durations_s) * scans
    if count > expected or (run.status == "completed" and count != expected):
        raise ValueError("Unexpected Rabiflops time sweep window count.")
    for index, window in enumerate(run.acquisitions):
        idx = window.head.idx
        if ((idx.set, idx.repetition) != divmod(index, scans)
                or window.data.shape != (1, n_samples) or window.head.channel_order != [0]):
            raise ValueError(f"Unexpected Rabiflops time sweep coordinates or shape at ADC window {index}.")
    return RabiflopsTimeMetadata(
        durations_s.astype(float), scans, float(amplitude), echo, n_samples,
        integration_width, phase_width, exclude_last, float(refocusing_ratio),
    )


def analyze_rabiflops_time_mrd(path_or_run: str | Path | MrdRun) -> RabiflopsTimeAnalysis | None:
    """Reconstruct the sweep analysis from its saved samples and effective dwell."""
    run = path_or_run if isinstance(path_or_run, MrdRun) else read_mrd(path_or_run)
    metadata = rabiflops_time_metadata(run)
    if run.status != "completed":
        return None
    dwell = effective_dwell_s(run.acquisitions[0])
    if any(effective_dwell_s(window) != dwell for window in run.acquisitions):
        raise ValueError("Rabiflops time sweep analysis requires a common effective dwell.")
    windows = np.stack([adc.data[0] for adc in run.acquisitions])
    return analyze_rabiflops_time(
        windows.reshape(len(metadata.durations_s), metadata.n_scans, metadata.n_samples),
        metadata.durations_s, dwell_s=dwell, amplitude_percent=metadata.amplitude_percent,
        echo=metadata.echo, integration_width_hz=metadata.integration_width_hz,
        phase_width_hz=metadata.phase_width_hz, exclude_last=metadata.exclude_last,
        refocusing_ratio=metadata.refocusing_ratio,
    )
