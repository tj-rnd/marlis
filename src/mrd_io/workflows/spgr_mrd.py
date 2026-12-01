"""Record one SPGR calibration and analyze it from the saved ADC windows."""

from dataclasses import dataclass, replace
import json
from math import isfinite
from pathlib import Path
from typing import Literal
from uuid import uuid4

import mrd
import numpy as np
from pypulseq import Sequence

from acquisition_run import MrdOutput, run_acquisition
from control_system.interface import AdcWindow, Controller, WindowCallback
from mrd_io import MrdRun, effective_dwell_s, read_mrd
from sequences.spgr.analysis import analyze_spgr


_METADATA = "qa.spgr.v1"
_AXES = "xyz"
_SEQUENCE_FIELDS = {
    "fov": "FOV", "dwell": "DwellTime", "te_1": "TE1", "te_2": "TE2", "tr_1": "TR1",
    "tr_2_factor": "TR2Factor", "flip_angle_deg": "FlipAngleDeg", "rf_duration": "RFDuration",
    "rewinding_time": "RewindingTime", "spoiler_cycles": "SpoilerCycles", "spoiler_extent": "SpoilerExtent",
    "n_dummies": "DummyPulses", "n_readout": "ReadoutSamples", "n_repetitions": "Repetitions",
    "projection_axes": "ProjectionAxes",
}
_ANALYSIS_FIELDS = (
    "fov", "dwell", "te_1", "te_2", "tr_2_factor", "flip_angle_deg", "projection_axes",
    "rf_amp_max_hz", "shim_offsets", "gamma_hz_per_t", "signal_phase_sign", "discard_repetitions",
    "snr_threshold",
)


@dataclass(frozen=True)
class SpgrResult:
    metadata: dict
    windows: tuple[AdcWindow, ...]
    dwell_s: float | None
    analysis: dict | None
    status: Literal["completed", "failed", "unclosed"]
    detail: str = ""


def _validate_metadata(metadata: dict) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("SPGR metadata must be an object.")
    try:
        axes = metadata["projection_axes"]
        repetitions = metadata["n_repetitions"]
        discard = metadata["discard_repetitions"]
        sign = metadata["signal_phase_sign"]
        readout = metadata["n_readout"]
        dummies = metadata["n_dummies"]
        shims = metadata["shim_offsets"]
        positive = [metadata[key] for key in (
            "fov", "dwell", "te_1", "te_2", "tr_1", "tr_2_factor",
            "flip_angle_deg", "rf_amp_max_hz", "gamma_hz_per_t", "snr_threshold",
        )]
        if (not isinstance(axes, (list, tuple)) or not axes
                or any(axis not in ("x", "y", "z") for axis in axes) or len(set(axes)) != len(axes)
                or any(type(value) is not int for value in (repetitions, discard, readout, dummies, sign))
                or discard < 0 or repetitions - discard < 2 or readout < 4 or dummies < 0
                or sign not in (-1, 1)
                or not isinstance(shims, (list, tuple)) or len(shims) != 3
                or any(type(value) not in (int, float) or not isfinite(value) for value in (*positive, *shims))
                or min(positive) <= 0 or metadata["te_2"] <= metadata["te_1"]
                or metadata["tr_2_factor"] <= 1 or metadata["flip_angle_deg"] >= 90):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "Invalid SPGR metadata. Use distinct XYZ axes, valid TE/TR, a resolved receiver sign, "
            "and at least two repetitions after discarding the initial repetitions."
        ) from error


def _counters(index: int, metadata: dict) -> mrd.EncodingCounters:
    axis_index, within_axis = divmod(index, 3 * metadata["n_repetitions"])
    repetition, echo = divmod(within_axis, 3)
    return mrd.EncodingCounters(
        repetition=repetition, contrast=echo, user=[_AXES.index(metadata["projection_axes"][axis_index])],
    )


def run_spgr_mrd(
    controller: Controller, path: str | Path, *, sequence: Sequence,
    rf_full_scale_hz: float, shims_mt_per_m: tuple[float, float, float],
    signal_phase_sign: int = -1, discard_repetitions: int = 8, snr_threshold: float = 2.0,
    on_window: WindowCallback | None = None,
) -> SpgrResult:
    """Acquire all axes in one MRD and analyze only after a complete closure."""
    definitions = sequence.definitions
    if definitions.get("Name") != "spgr":
        raise ValueError("Supply a sequence from build_spgr.")
    metadata = {key: definitions[definition] for key, definition in _SEQUENCE_FIELDS.items()}
    metadata.update(
        rf_amp_max_hz=float(rf_full_scale_hz), shim_offsets=tuple(map(float, shims_mt_per_m)),
        gamma_hz_per_t=float(sequence.system.gamma), signal_phase_sign=signal_phase_sign,
        discard_repetitions=discard_repetitions, snr_threshold=float(snr_threshold),
        spoiler_extent=tuple(map(float, metadata["spoiler_extent"])),
        echo_roles=("short_tr_te1", "long_tr_te1", "long_tr_te2"),
    )
    metadata = {key: value.item() if isinstance(value, np.generic) else value for key, value in metadata.items()}
    _validate_metadata(metadata)
    expected_count = len(metadata["projection_axes"]) * metadata["n_repetitions"] * 3
    counts = [block.adc.num_samples for block_id in sequence.block_events
              if (block := sequence.get_block(block_id)).adc is not None]
    if len(counts) != expected_count or set(counts) != {metadata["n_readout"]}:
        raise ValueError("SPGR Pulseq events do not match the ADC window plan.")
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name="spgr",
        ),
        sequence_parameters=mrd.SequenceParametersType(
            t_e=[metadata["te_1"] * 1000, metadata["te_2"] * 1000],
            t_r=[metadata["tr_1"] * 1000, metadata["tr_1"] * metadata["tr_2_factor"] * 1000],
            flip_angle_deg=[metadata["flip_angle_deg"]],
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )
    acquisition = run_acquisition(
        controller, sequence, on_window=on_window,
        mrd_output=MrdOutput(Path(path), header, lambda index: _counters(index, metadata)),
    )
    result = read_spgr_mrd(path)
    if acquisition.outcome.status != "completed":
        return replace(result, detail=acquisition.outcome.detail or result.detail)
    return result


def read_spgr_mrd(path: str | Path | MrdRun) -> SpgrResult:
    """Reopen a complete or interrupted SPGR run using its saved calibration inputs."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != "spgr":
        raise ValueError("This MRD does not identify an SPGR acquisition.")
    params = run.header.user_parameters
    records = [] if params is None else [
        item.value for item in params.user_parameter_string if item.name == _METADATA
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous SPGR MRD metadata.")
    metadata = json.loads(records[0])
    _validate_metadata(metadata)
    axis_count = len(metadata["projection_axes"])
    repetitions = metadata["n_repetitions"]
    readout = metadata["n_readout"]
    expected = axis_count * repetitions * 3
    count = len(run.acquisitions)
    if count > expected or (run.status == "completed" and count != expected):
        raise ValueError("Unexpected SPGR MRD window count.")
    dwell = None
    windows = []
    for index, adc in enumerate(run.acquisitions):
        if adc.head.idx != _counters(index, metadata) or adc.data.shape != (1, readout):
            raise ValueError("An SPGR window has invalid dimensions or counters.")
        window_dwell = effective_dwell_s(adc)
        if dwell is not None and dwell != window_dwell:
            raise ValueError("SPGR windows must share one effective dwell.")
        dwell = window_dwell
        samples = adc.data[0].view()
        samples.setflags(write=False)
        windows.append(AdcWindow(index, samples, window_dwell))
    analysis = None
    detail = ""
    if run.status == "completed":
        if (dwell - metadata["dwell"]) * readout > 1e-12:
            raise ValueError("Effective SPGR ADC exceeds the flat readout.")
        data = np.stack([window.samples for window in windows]).reshape(axis_count, repetitions, 3, readout)
        analysis = analyze_spgr(data, effective_dwell=dwell, **{key: metadata[key] for key in _ANALYSIS_FIELDS})
    else:
        detail = f"Received {count} of {expected} SPGR windows."
    return SpgrResult(metadata, tuple(windows), dwell, analysis, run.status, detail)
