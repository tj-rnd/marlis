"""Archive and replay non-imaging inversion-recovery and echo-train measurements."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import NDArray
from pypulseq import Sequence

from acquisition_run import run_acquisition
from control_system.interface import AdcWindow, Controller, WindowCallback
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd


_T1 = "t1_measurement"
_T2 = "t2_measurement"
_METADATA = "qa.relaxation_measurement.v1"
_DUMMY = mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA


@dataclass(frozen=True)
class RelaxationMeasurementResult:
    """Whole scans in [scan, TI or TE, sample] order and any trailing partial scan."""

    sequence_name: str
    data: NDArray[np.complex64]
    partial_data: NDArray[np.complex64]
    times_s: NDArray[np.float64]
    dwell_s: float | None
    status: Literal["completed", "failed", "unclosed"]
    center_samples: int
    first_echo: int
    last_echo: int | None


def _validate_layout(name, metadata):
    try:
        scans = metadata["scans"]
        dummies = metadata["dummies"]
        readout = metadata["readout_samples"]
        center = metadata["center_samples"]
        first = metadata["first_echo"]
        last = metadata["last_echo"]
        times = np.asarray(metadata["times_s"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid relaxation measurement metadata.") from error
    if (any(type(value) is not int for value in (scans, dummies, readout, center, first))
            or scans < 1 or dummies < 0 or not 1 <= center <= readout
            or times.ndim != 1 or len(times) < 3 or not np.all(np.isfinite(times) & (times > 0))
            or len(np.unique(times)) != len(times)):
        raise ValueError("Invalid relaxation measurement dimensions or times.")
    if name == _T1:
        if dummies or first != 1 or last is not None:
            raise ValueError("A T1 measurement uses every inversion time and no dummy readouts.")
    elif (type(last) is not int or not 1 <= first <= last <= len(times) or last - first < 2
          or not np.all(np.diff(times) > 0)):
        raise ValueError("Select an inclusive range of at least three ordered echoes.")
    return scans, dummies, readout, center, first, last, times


def _window_counters(name, index, points, dummies):
    scan, point = divmod(index, points)
    return mrd.EncodingCounters(
        repetition=scan,
        average=None if scan < dummies else scan - dummies,
        set=point if name == _T1 else None,
        contrast=point if name == _T2 else None,
    )


def run_relaxation_measurement_mrd(
    controller: Controller, path: str | Path, *, sequence: Sequence, center_samples: int = 5,
    first_echo: int = 1, last_echo: int | None = None, on_window: WindowCallback | None = None,
) -> RelaxationMeasurementResult:
    """Save each ADC window immediately and reopen a completed measurement."""
    definitions = sequence.definitions
    name = definitions.get("Name")
    if name not in (_T1, _T2):
        raise ValueError("Supply a T1 or T2 measurement sequence.")
    time_key = "InversionTimes" if name == _T1 else "EchoTimes"
    times = np.asarray(definitions[time_key], dtype=float)
    if name == _T2 and last_echo is None:
        last_echo = times.size
    metadata = {
        "scans": int(definitions["Scans"]),
        "dummies": int(definitions.get("Dummies", 0)),
        "readout_samples": int(definitions["ReadoutSamples"]),
        "center_samples": center_samples,
        "first_echo": first_echo,
        "last_echo": last_echo,
        "times_s": times.tolist(),
        "requested_dwell_s": float(definitions["DwellTime"]),
        "fit_model": "abs(A - B * exp(-TI / T1))" if name == _T1 else "A * exp(-TE / T2)",
    }
    for definition, key in (
        ("RFExcPhaseDeg", "tx_exc_phase_deg"),
        ("RFRefPhaseDeg", "tx_ref_phase_deg"),
        ("RecoveryDelay", "recovery_delay_s"),
    ):
        if definition in definitions:
            metadata[key] = np.asarray(definitions[definition], dtype=float).tolist()
    scans, dummies, readout, _, _, _, times = _validate_layout(name, metadata)
    expected = (scans + dummies) * len(times)
    readouts = (sequence.get_block(block_id).adc for block_id in sequence.block_events)
    if [adc.num_samples for adc in readouts if adc is not None] != [readout] * expected:
        raise ValueError("The relaxation measurement layout does not match the Pulseq ADC events.")
    times_ms = (times * 1000).tolist()
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(measurement_id=str(uuid4()), sequence_name=name),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=None if "TR" not in definitions else [float(definitions["TR"]) * 1000],
            t_i=times_ms if name == _T1 else None,
            t_e=[float(definitions["TE"]) * 1000] if name == _T1 else times_ms,
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )
    with MrdWriter(path, header, expected_windows=expected) as writer:
        def receive(window: AdcWindow) -> None:
            counters = _window_counters(name, window.index, len(times), dummies)
            writer.append_window(
                window.index, window.samples[np.newaxis, :], dwell_s=window.dwell_s, counters=counters,
                flags=_DUMMY if counters.repetition < dummies else mrd.AcquisitionFlags(0),
            )
            if on_window is not None:
                on_window(window)

        acquisition = run_acquisition(controller, sequence, on_window=receive)
        status = acquisition.outcome.status
        detail = acquisition.outcome.detail
        if status == "completed" and len({window.dwell_s for window in acquisition.windows}) != 1:
            status = "failed"
            detail = "Relaxation measurement windows must share one effective dwell."
        writer.finish(status)
    if status != "completed":
        raise RuntimeError(f"Relaxation measurement incomplete. {detail} Saved MRD: {path}")
    return read_relaxation_measurement_mrd(path)


def read_relaxation_measurement_mrd(path_or_run: str | Path | MrdRun) -> RelaxationMeasurementResult:
    """Recover raw ADC windows and fitting inputs without modifying the MRD."""
    run = path_or_run if isinstance(path_or_run, MrdRun) else read_mrd(path_or_run)
    info = run.header.measurement_information
    if info is None or info.sequence_name not in (_T1, _T2):
        raise ValueError("This MRD does not identify a relaxation measurement.")
    name = info.sequence_name
    params = run.header.user_parameters
    records = [] if params is None else [
        entry.value for entry in params.user_parameter_string if entry.name == _METADATA
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous relaxation measurement metadata.")
    scans, dummies, readout, center, first, last, times = _validate_layout(name, json.loads(records[0]))
    points = len(times)
    count = len(run.acquisitions)
    expected = (scans + dummies) * points
    if count > expected or (run.status == "completed" and count != expected):
        raise ValueError("Unexpected relaxation measurement window count.")

    dwell_values = set()
    for index, adc in enumerate(run.acquisitions):
        counters = _window_counters(name, index, points, dummies)
        if (adc.head.idx != counters or adc.data.shape != (1, readout)
                or bool(adc.head.flags & _DUMMY) != (counters.repetition < dummies)):
            raise ValueError("A relaxation measurement window has invalid dimensions, counters or flags.")
        dwell_values.add(effective_dwell_s(adc))
    dwell = next(iter(dwell_values)) if len(dwell_values) == 1 else None
    if run.status == "completed" and dwell is None:
        raise ValueError("Relaxation measurement windows must share one effective dwell.")

    windows = np.asarray([adc.data[0] for adc in run.acquisitions[dummies * points:]],
                         dtype=np.complex64).reshape(-1, readout)
    complete = len(windows) // points * points
    return RelaxationMeasurementResult(
        name, windows[:complete].reshape(-1, points, readout), windows[complete:],
        times, dwell, run.status, center, first, last,
    )
