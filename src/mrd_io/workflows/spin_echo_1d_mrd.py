"""Record a projection or a complete gradient efficiency protocol in one MRD."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
import struct
from uuid import uuid4

import mrd
import numpy as np
from pypulseq import Sequence

from acquisition_run import MrdOutput, run_acquisition
from control_system.interface import AdcWindow, Controller, WindowCallback
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from sequences.spin_echo_1d.gradient_efficiency_1d import (
    GRADIENT_EFFICIENCY_RF_DURATION_S, phantom_lengths_xyz, run_gradient_efficiency_calibration,
)
from sequences.spin_echo_1d.spin_echo_1d import Projection1D, analyze_spin_echo_1d


_PREFIX = "qa.spin_echo_1d."


def _header(name: str, *, doubles: dict, strings: dict) -> mrd.Header:
    return mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=name,
        ),
        user_parameters=mrd.UserParametersType(
            user_parameter_double=[
                mrd.UserParameterDoubleType(name=_PREFIX + key, value=value)
                for key, value in doubles.items()
            ],
            user_parameter_string=[
                mrd.UserParameterStringType(name=_PREFIX + key, value=value)
                for key, value in strings.items()
            ],
        ),
    )


def run_spin_echo_1d_mrd(
    controller: Controller, path: str | Path, *, sequence: Sequence,
    on_window: WindowCallback | None = None,
):
    """Store a single projection, including the inputs for spatial reconstruction."""
    definitions = sequence.definitions
    if definitions.get("Name") != "spin_echo_1d":
        raise ValueError("Supply a sequence from build_spin_echo_1d.")
    doubles = {"fov_m": definitions["FOV"], "requested_dwell_s": definitions["DwellTime"]}
    if "RFRefocusingDuration" in definitions:
        doubles["excitation_duration_s"] = definitions["RFDuration"]
        doubles["refocusing_duration_s"] = definitions["RFRefocusingDuration"]
    header = _header(
        "spin_echo_1d",
        doubles=doubles,
        strings={"axis": definitions["Axis"]},
    )
    header.sequence_parameters = mrd.SequenceParametersType(
        t_r=[definitions["TR"] * 1000], t_e=[definitions["TE"] * 1000],
    )
    return run_acquisition(controller, sequence, on_window=on_window, mrd_output=MrdOutput(Path(path), header))


def analyze_spin_echo_1d_mrd(path: str | Path | MrdRun, *, allow_partial: bool = False) -> Projection1D | None:
    """Reconstruct a complete single projection from its stored ADC windows."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != "spin_echo_1d":
        raise ValueError("This MRD does not identify a single spin echo 1D projection.")
    if run.status != "completed" and not allow_partial:
        return None
    params = run.header.user_parameters
    doubles = {item.name: item.value for item in params.user_parameter_double}
    try:
        fov_m = doubles[_PREFIX + "fov_m"]
        requested_dwell = doubles[_PREFIX + "requested_dwell_s"]
    except KeyError as error:
        raise ValueError(f"Missing spin echo 1D reconstruction metadata: {error}") from error
    windows = run.acquisitions
    if not windows:
        raise ValueError("Completed projection has no ADC windows.")
    dwell = effective_dwell_s(windows[0])
    shape = windows[0].data.shape
    if shape[0] != 1 or any(window.data.shape != shape or effective_dwell_s(window) != dwell
                            for window in windows):
        raise ValueError("Projection windows must share one receiver channel, shape and dwell.")
    return analyze_spin_echo_1d(
        np.stack([window.data[0] for window in windows]), dwell_s=dwell,
        fov_m=fov_m, requested_dwell_s=requested_dwell,
    )


def gradient_phantom_lengths_m(metadata: Mapping[str, float]) -> tuple[float, float, float]:
    """Read reference lengths in physical XYZ order, including scalar legacy metadata."""
    keys = tuple(_PREFIX + f"known_length_{axis}_m" for axis in "xyz")
    try:
        lengths = (tuple(metadata[key] for key in keys)
                   if any(key in metadata for key in keys) else metadata[_PREFIX + "known_length_m"])
        fov = metadata[_PREFIX + "fov_m"]
    except KeyError as error:
        raise ValueError(f"Incomplete gradient efficiency length metadata: {error}") from error
    return phantom_lengths_xyz(lengths, fov)


def run_gradient_efficiency_mrd(
    controller: Controller,
    path: str | Path,
    *,
    initial_full_scale_t_per_m: tuple[float, float, float],
    known_length_m: float | tuple[float, float, float],
    axes: tuple[str, ...] = ("y",),
    n_iterations: int = 2,
    fov_m: float = 0.25,
    threshold_fraction: float = 0.02,
    noise_sigma: float = 5.0,
    on_window: Callable[[int], None] | None = None,
    on_measurement=None,
    **sequence_parameters,
):
    """Record the full calibration while using one unchanged controller profile."""
    if len(initial_full_scale_t_per_m) != 3:
        raise ValueError("Supply three initial gradient full scales in T/m.")
    lengths_xyz = phantom_lengths_xyz(known_length_m, fov_m)
    lengths_metadata = {f"known_length_{axis}_m": value for axis, value in zip("xyz", lengths_xyz, strict=True)}
    if len(set(lengths_xyz)) == 1:
        lengths_metadata["known_length_m"] = lengths_xyz[0]
    rf_metadata = {}
    if sequence_parameters.get("double_refocus_duration", False):
        duration = sequence_parameters.get("rf_duration", GRADIENT_EFFICIENCY_RF_DURATION_S)
        rf_metadata = {"excitation_duration_s": duration, "refocusing_duration_s": 2 * duration}
    header = _header(
        "gradient_efficiency",
        doubles={
            "fov_m": fov_m, **lengths_metadata, **rf_metadata,
            "threshold_fraction": threshold_fraction, "noise_sigma": noise_sigma,
            "requested_dwell_s": sequence_parameters.get("dwell", 50e-6),
            **{f"initial_{axis}_t_per_m": value
               for axis, value in zip("xyz", initial_full_scale_t_per_m, strict=True)},
        },
        strings={
            "axes": ",".join(axes),
            "n_iterations": str(n_iterations),
            "window_metadata": (
                "idx.set: trial index; idx.repetition: scan index; "
                "idx.user: XYZ axis index (0=x), one-based axis iteration; "
                "user_int[2:4]: commanded FOV in m, IEEE754 binary64 high then low signed int32"
            ),
        },
    )

    index = 0
    trial = 0
    failure = ""
    with MrdWriter(path, header, expected_windows=None) as writer:
        def acquire(sequence: Sequence):
            nonlocal index, trial, failure
            scans = int(sequence.definitions["Scans"])
            axis = "xyz".index(sequence.definitions["Axis"])
            iteration = trial % n_iterations + 1
            fov_words = struct.unpack(">ii", struct.pack(">d", sequence.definitions["FOV"]))
            writer.plan_windows(scans)

            def receive(window: AdcWindow):
                writer.append_window(
                    index + window.index, window.samples[np.newaxis, :], dwell_s=window.dwell_s,
                    counters=mrd.EncodingCounters(set=trial, repetition=window.index, user=[axis, iteration]),
                    extra_user_int=fov_words,
                )
                if on_window is not None:
                    on_window(index + window.index + 1)

            acquisition = run_acquisition(controller, sequence, on_window=receive)
            if acquisition.outcome.status == "failed":
                failure = acquisition.outcome.detail
                return [], None, "failed"
            dwell = acquisition.windows[0].dwell_s
            if any(window.dwell_s != dwell for window in acquisition.windows):
                raise ValueError("Every scan of a trial must have the same effective dwell.")
            index += len(acquisition.windows)
            trial += 1
            return np.stack([window.samples for window in acquisition.windows]), dwell, "completed"

        result = run_gradient_efficiency_calibration(
            acquire, system=controller.system, initial_full_scale_t_per_m=initial_full_scale_t_per_m,
            known_length_m=lengths_xyz, axes=axes, n_iterations=n_iterations, fov_m=fov_m,
            threshold_fraction=threshold_fraction, noise_sigma=noise_sigma,
            on_measurement=on_measurement, **sequence_parameters,
        )
        writer.finish(result.status)
    return replace(result, detail=failure) if failure else result
