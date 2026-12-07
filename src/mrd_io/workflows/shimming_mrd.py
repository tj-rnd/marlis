"""Archive an adaptive shimming run in one binary MRD file."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import struct
from uuid import uuid4

import mrd
import numpy as np
from pypulseq import Sequence

from acquisition_run import run_acquisition
from control_system.interface import AdcWindow, Controller
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from sequences.fid.shimming import ShimMeasurement, ShimOffsets, ShimmingResult, run_shimming
from sequences.spin_echo.shimming_se import run_shimming_se


_ROLES = ("initial", "x+", "x-", "y+", "y-", "z+", "z-", "validation")
_PREFIX = "qa.shimming."
_SEARCHES = {"shimming": run_shimming, "spin_echo_shimming": run_shimming_se}


def run_shimming_mrd(
    controller_for_offsets: Callable[[ShimOffsets], Controller],
    path: str | Path,
    *,
    sequence: Sequence,
    initial_offsets_mt_per_m: ShimOffsets,
    peak_width_hz: float = 10_000.0,
    on_trial: Callable[[str], None] | None = None,
    on_measurement: Callable[[ShimMeasurement], None] | None = None,
    **search_parameters,
) -> ShimmingResult:
    """Run one adaptive search in one MRD. The factory applies temporary XYZ offsets.

    A failed trial stops the search and preserves any complete windows received.
    An exception propagates after attempting to close the file as failed.
    """
    sequence_name = sequence.definitions.get("Name")
    search = _SEARCHES.get(sequence_name)
    if search is None:
        raise ValueError("Supply a sequence from a supported shimming builder.")
    metric_settings = {"peak_width_hz": peak_width_hz} if sequence_name == "shimming" else {}
    rf_metadata = {}
    if "RFRefocusingDuration" in sequence.definitions:
        rf_metadata["excitation_duration_s"] = sequence.definitions["RFDuration"]
        rf_metadata["refocusing_duration_s"] = sequence.definitions["RFRefocusingDuration"]
    scans = int(sequence.definitions["Scans"])
    samples = int(sequence.definitions["ReadoutSamples"])
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=sequence_name,
        ),
        user_parameters=mrd.UserParametersType(
            user_parameter_long=[
                mrd.UserParameterLongType(name=_PREFIX + "version", value=1),
                mrd.UserParameterLongType(name=_PREFIX + "scans_per_trial", value=scans),
                mrd.UserParameterLongType(name=_PREFIX + "samples_per_window", value=samples),
            ],
            user_parameter_double=[
                *(mrd.UserParameterDoubleType(name=_PREFIX + key, value=value)
                  for key, value in (metric_settings | rf_metadata).items()),
                mrd.UserParameterDoubleType(
                    name=_PREFIX + "requested_dwell_s", value=sequence.definitions["DwellTime"],
                ),
            ],
            user_parameter_string=[
                mrd.UserParameterStringType(
                    name=_PREFIX + "role_codes", value=",".join(_ROLES),
                ),
                mrd.UserParameterStringType(
                    name=_PREFIX + "adc_metadata",
                    value="idx.set: trial index; idx.repetition: scan index; idx.user[0]: role code; "
                          "user_int[2:8]: XYZ mT/m, IEEE754 binary64 per axis, high then low signed int32",
                ),
            ],
        ),
    )

    trial_index = -1
    role_code = 0

    def start_trial(role: str) -> None:
        nonlocal trial_index, role_code
        trial_index += 1
        role_code = _ROLES.index(role)
        if on_trial is not None:
            on_trial(role)

    with MrdWriter(path, header, expected_windows=None) as writer:
        def acquire(plan: Sequence, offsets: ShimOffsets):
            writer.plan_windows(scans)
            words = struct.unpack(">6i", struct.pack(">3d", *offsets))

            def receive(window: AdcWindow) -> None:
                writer.append_window(
                    trial_index * scans + window.index,
                    window.samples[np.newaxis, :],
                    dwell_s=window.dwell_s,
                    counters=mrd.EncodingCounters(
                        set=trial_index, repetition=window.index, user=[role_code],
                    ),
                    extra_user_int=words,
                )

            result = run_acquisition(controller_for_offsets(offsets), plan, on_window=receive)
            if result.outcome.status == "failed":
                return [], None, "failed"
            if result.outcome.status != "completed":
                raise ValueError(f"Unexpected shim acquisition status {result.outcome.status!r}.")
            dwell = result.windows[0].dwell_s
            if any(window.dwell_s != dwell for window in result.windows):
                raise ValueError("Each shim trial requires a common effective dwell.")
            return np.stack([window.samples for window in result.windows]), dwell, "completed"

        result = search(
            acquire, sequence=sequence, initial_offsets_mt_per_m=initial_offsets_mt_per_m,
            **metric_settings,
            on_trial=start_trial, on_measurement=on_measurement, **search_parameters,
        )
        writer.finish(result.status)
    return result


@dataclass(frozen=True)
class ShimMrdTrial:
    index: int
    role: str
    offsets_mt_per_m: ShimOffsets
    windows: tuple[mrd.Acquisition, ...]


def read_shimming_mrd(path: str | Path | MrdRun) -> tuple[MrdRun, tuple[ShimMrdTrial, ...]]:
    """Reopen the run and group available windows by validated trial metadata."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name not in _SEARCHES or not info.measurement_id:
        raise ValueError("This MRD does not identify a shimming run.")
    params = run.header.user_parameters
    integers = {p.name: p.value for p in params.user_parameter_long}
    codes = [p.value for p in params.user_parameter_string if p.name == _PREFIX + "role_codes"]
    scans = integers.get(_PREFIX + "scans_per_trial", 0)
    samples = integers.get(_PREFIX + "samples_per_window", 0)
    if (len(integers) != len(params.user_parameter_long) or integers.get("qa.schema_version") != 2
            or integers.get(_PREFIX + "version") != 1 or codes != [",".join(_ROLES)]
            or scans < 1 or samples < 1):
        raise ValueError("Missing or unsupported shimming MRD metadata.")

    trials = []
    dwell = None
    for trial_index, group in groupby(run.acquisitions, key=lambda adc: adc.head.idx.set):
        windows = tuple(group)
        role_words = windows[0].head.idx.user
        offsets_words = windows[0].head.user_int[2:]
        if (trial_index != len(trials) or len(role_words) != 1 or role_words[0] >= len(_ROLES)
                or len(offsets_words) != 6 or len(windows) > scans):
            raise ValueError("Invalid shimming MRD trial metadata.")
        role = _ROLES[role_words[0]]
        offsets = struct.unpack(">3d", struct.pack(">6i", *offsets_words))
        if ((trial_index == 0) != (role == "initial") or not np.all(np.isfinite(offsets))
                or (trials and (trials[-1].role == "validation" or len(trials[-1].windows) != scans))):
            raise ValueError("Invalid shimming MRD trial order or offsets.")
        for index, window in enumerate(windows):
            if (window.head.idx.repetition != index or window.head.idx.user != role_words
                    or window.head.user_int[2:] != offsets_words or window.data.shape != (1, samples)):
                raise ValueError("Inconsistent shimming MRD window metadata.")
            window_dwell = effective_dwell_s(window)
            if run.status == "completed" and dwell is not None and window_dwell != dwell:
                raise ValueError("Complete shimming MRD requires a common effective dwell.")
            dwell = window_dwell
        trials.append(ShimMrdTrial(trial_index, role, offsets, windows))

    if run.status == "completed" and (
        not trials or trials[-1].role != "validation" or len(trials[-1].windows) != scans
    ):
        raise ValueError("Complete shimming MRD requires a full final validation trial.")
    return run, tuple(trials)
