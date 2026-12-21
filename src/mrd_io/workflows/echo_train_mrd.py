"""Store and reopen the repeated RARE and DWI echo-train diagnostics."""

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


_DWI_NAME = "dwi_echo_train"
_NAMES = ("rare_echo_train", _DWI_NAME)
_METADATA = "qa.echo_train.v1"
_DUMMY = mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA


@dataclass(frozen=True)
class EchoTrainResult:
    """Whole non-dummy repetitions, indexed by [repetition, echo, ADC sample]."""

    data: NDArray[np.complex64]
    dwell_s: float | None
    echo_times_s: NDArray[np.float64]
    center_samples: int
    status: Literal["completed", "failed", "unclosed"]
    b_trace_s_per_mm2: NDArray[np.float64] | None


def run_echo_train_mrd(
    controller: Controller, path: str | Path, *, sequence: Sequence, center_samples: int = 5,
    on_window: WindowCallback | None = None,
) -> EchoTrainResult:
    """Persist each ADC window in one MRD and reopen the completed run."""
    definitions = sequence.definitions
    name = definitions.get("Name")
    if name not in _NAMES:
        raise ValueError("Supply a RARE or DWI echo-train sequence.")
    echoes = int(definitions["ETL"])
    repetitions = int(definitions["Repetitions"])
    dummies = int(definitions["Dummies"])
    readout = int(definitions["ReadoutSamples"])
    if type(center_samples) is not int or not 1 <= center_samples <= readout:
        raise ValueError("Center samples must be an integer within the ADC readout.")

    echo_times = np.asarray(definitions["EchoTimes"], dtype=float)
    metadata = {
        "echoes": echoes,
        "repetitions": repetitions,
        "dummies": dummies,
        "readout_samples": readout,
        "center_samples": center_samples,
        "echo_times_s": echo_times.tolist(),
        "requested_dwell_s": float(definitions["DwellTime"]),
    }
    if name == _DWI_NAME:
        metadata.update(
            b_trace_s_per_mm2=np.asarray(definitions["BTrace_s_per_mm2"], dtype=float).tolist(),
            b_matrix_s_per_mm2=np.asarray(definitions["BMatrix_s_per_mm2"], dtype=float).reshape(echoes, 3, 3).tolist(),
            preparation_b_s_per_mm2=float(definitions["PreparationB_s_per_mm2"]),
        )
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=name,
        ),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[float(definitions["TR"]) * 1000],
            t_e=(echo_times * 1000).tolist(),
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )
    expected = (dummies + repetitions) * echoes
    with MrdWriter(path, header, expected_windows=expected) as writer:
        def receive(window: AdcWindow) -> None:
            repetition, echo = divmod(window.index, echoes)
            writer.append_window(
                window.index, window.samples[np.newaxis, :], dwell_s=window.dwell_s,
                counters=mrd.EncodingCounters(repetition=repetition, contrast=echo),
                flags=_DUMMY if repetition < dummies else mrd.AcquisitionFlags(0),
            )
            if on_window is not None:
                on_window(window)

        acquisition = run_acquisition(controller, sequence, on_window=receive)
        writer.finish(acquisition.outcome.status)
    if acquisition.outcome.status != "completed" or len(acquisition.windows) != expected:
        detail = acquisition.outcome.detail or f"Received {len(acquisition.windows)} of {expected} windows."
        raise RuntimeError(f"Echo-train acquisition incomplete. {detail} Saved MRD: {path}")
    return read_echo_train_mrd(path)


def read_echo_train_mrd(path: str | Path | MrdRun) -> EchoTrainResult:
    """Read whole non-dummy repetitions, including any saved before an interruption."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name not in _NAMES:
        raise ValueError("This MRD does not identify an echo-train acquisition.")
    params = run.header.user_parameters
    records = [] if params is None else [
        item.value for item in params.user_parameter_string if item.name == _METADATA
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous echo-train MRD metadata.")
    try:
        metadata = json.loads(records[0])
        echoes, repetitions, dummies, readout, center_samples = (
            metadata[key] for key in ("echoes", "repetitions", "dummies", "readout_samples", "center_samples")
        )
        echo_times = np.asarray(metadata["echo_times_s"], dtype=float)
        b_trace = (np.asarray(metadata["b_trace_s_per_mm2"], dtype=float)
                   if info.sequence_name == _DWI_NAME else None)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid echo-train MRD metadata.") from error
    if (any(type(value) is not int for value in (echoes, repetitions, dummies, readout, center_samples))
            or min(echoes, repetitions) < 1 or dummies < 0 or not 1 <= center_samples <= readout
            or echo_times.shape != (echoes,) or not np.all(np.isfinite(echo_times))
            or (b_trace is not None and (b_trace.shape != (echoes,) or not np.all(np.isfinite(b_trace))))):
        raise ValueError("Invalid echo-train MRD dimensions or timing.")

    count = len(run.acquisitions)
    expected = (dummies + repetitions) * echoes
    if count > expected or (run.status == "completed" and count != expected):
        raise ValueError("Unexpected echo-train MRD window count.")
    dwell = None
    for index, adc in enumerate(run.acquisitions):
        repetition, echo = divmod(index, echoes)
        idx = adc.head.idx
        if (idx is None or (idx.repetition, idx.contrast) != (repetition, echo)
                or bool(adc.head.flags & _DUMMY) != (repetition < dummies)
                or adc.data.shape != (1, readout)):
            raise ValueError("An echo-train window has invalid dimensions, counters or flags.")
        window_dwell = effective_dwell_s(adc)
        if dwell is not None and dwell != window_dwell:
            raise ValueError("Echo-train windows must share one effective dwell.")
        dwell = window_dwell

    start = dummies * echoes
    stop = count // echoes * echoes
    windows = [adc.data[0] for adc in run.acquisitions[start:stop]]
    data = np.asarray(windows, dtype=np.complex64).reshape(-1, echoes, readout)
    return EchoTrainResult(data, dwell, echo_times, center_samples, run.status, b_trace)
