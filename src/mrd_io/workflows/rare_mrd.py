"""Store and reconstruct a Cartesian RARE acquisition from one MRD file."""

from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np

from acquisition_run import Acquisition, run_acquisition
from control_system.interface import AdcWindow, Controller, WindowCallback
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from sequences.rare.rare import RarePlan, RareReconstruction, reconstruct_rare


_PREFIX = "qa.rare."
_NAVIGATION_FLAG = mrd.AcquisitionFlags.IS_NAVIGATION_DATA


def run_rare_mrd(
    controller: Controller,
    path: str | Path,
    *,
    plan: RarePlan,
    on_window: WindowCallback | None = None,
) -> Acquisition:
    """Write windows as they arrive, with nominal Pulseq k-vectors for image lines."""
    return _run_cartesian_mrd(controller, path, plan=plan, sequence_name="rare", on_window=on_window)


def _run_cartesian_mrd(
    controller: Controller,
    path: str | Path,
    *,
    plan: RarePlan,
    sequence_name: str,
    on_window: WindowCallback | None,
    extra_parameters: dict[str, str] | None = None,
    has_navigators: bool = False,
) -> Acquisition:
    seq = plan.sequence
    definitions = seq.definitions
    if definitions.get("Name") != sequence_name:
        raise ValueError("The sequence name does not match the requested imaging workflow.")
    n_readout, n_ph1, n_ph2 = map(int, definitions["Matrix"])
    fov = tuple(float(value) for value in definitions["FOV"])
    axes = definitions["Axes"]
    coordinates, _, _, _, _ = seq.calculate_kspace()
    if coordinates.shape != (3, len(plan.window_order) * n_readout):
        raise ValueError("The Pulseq ADC trajectory does not match the imaging window plan.")
    trajectories = coordinates[["xyz".index(axis) for axis in axes]].reshape(3, -1, n_readout)
    kinds = plan.window_order[:, 0]
    if not np.all(np.isfinite(trajectories[:, kinds == 2])):
        raise ValueError("The nominal image trajectories must be finite.")
    if has_navigators and not np.all(np.isfinite(trajectories[:, np.isin(kinds, (3, 4))])):
        raise ValueError("The nominal navigator trajectories must be finite.")

    space = mrd.EncodingSpaceType(
        matrix_size=mrd.MatrixSizeType(x=n_readout, y=n_ph1, z=n_ph2),
        field_of_view_mm=mrd.FieldOfViewMm(x=fov[0] * 1000, y=fov[1] * 1000, z=fov[2] * 1000),
    )
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=sequence_name,
        ),
        encoding=[mrd.EncodingType(
            encoded_space=space, recon_space=space, trajectory=mrd.Trajectory.CARTESIAN,
            echo_train_length=int(definitions["ETL"]),
        )],
        sequence_parameters=mrd.SequenceParametersType(t_r=[definitions["TR"] * 1000]),
        user_parameters=mrd.UserParametersType(
            user_parameter_long=[
                mrd.UserParameterLongType(name=_PREFIX + "averages", value=int(definitions["Averages"])),
            ],
            user_parameter_double=[
                mrd.UserParameterDoubleType(name=_PREFIX + name, value=value)
                for name, value in (
                    ("requested_dwell_s", float(definitions["DwellTime"])),
                    ("fov_read_m", fov[0]), ("fov_ph1_m", fov[1]), ("fov_ph2_m", fov[2]),
                )
            ],
            user_parameter_string=[
                mrd.UserParameterStringType(name=_PREFIX + "read_ph1_ph2_axes", value=axes),
                mrd.UserParameterStringType(
                    name=_PREFIX + "trajectory",
                    value="Nominal Pulseq, cycles/m, read/ph1/ph2, sampled at requested ADC times",
                ),
                mrd.UserParameterStringType(name=_PREFIX + "sampling_order", value=definitions["Order"]),
                mrd.UserParameterStringType(name=_PREFIX + "phase_mask",
                                            value="".join(np.where(plan.mask.ravel(), "1", "0"))),
                *(mrd.UserParameterStringType(name=name, value=value)
                  for name, value in (extra_parameters or {}).items()),
            ],
        ),
    )
    path = Path(path)
    with MrdWriter(path, header, expected_windows=len(plan.window_order)) as writer:
        def receive(window: AdcWindow) -> None:
            kind, average, ph2, ph1 = map(int, plan.window_order[window.index])
            flags = mrd.AcquisitionFlags(0)
            counters = None
            trajectory = None
            if kind == 0:
                flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
            elif kind == 1:
                flags = mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA
            elif has_navigators and kind in (3, 4):
                flags = _NAVIGATION_FLAG
                if kind == 4:
                    flags |= mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA
                # Navigator rows carry shot and navigator slot in place of phase indices.
                counters = mrd.EncodingCounters(average=average, repetition=ph2, contrast=ph1)
                trajectory = trajectories[:, window.index]
            else:
                counters = mrd.EncodingCounters(
                    average=average, kspace_encode_step_1=ph1, kspace_encode_step_2=ph2,
                )
                trajectory = trajectories[:, window.index]
            writer.append_window(
                window.index, window.samples[np.newaxis, :], dwell_s=window.dwell_s,
                counters=counters, flags=flags, trajectory=trajectory,
            )
            if on_window is not None:
                on_window(window)

        result = run_acquisition(controller, seq, on_window=receive)
        writer.finish(result.outcome.status)
    return Acquisition(result.windows, result.outcome, path)


def reconstruct_rare_mrd(
    path: str | Path | MrdRun, *, allow_partial: bool = False,
) -> RareReconstruction | None:
    """Rebuild the image from saved ADC windows and Cartesian encoding counters."""
    return _reconstruct_cartesian_mrd(path, sequence_name="rare", allow_partial=allow_partial)


def _reconstruct_cartesian_mrd(
    path: str | Path | MrdRun, *, sequence_name: str, allow_partial: bool,
) -> RareReconstruction | None:
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != sequence_name or len(run.header.encoding) != 1:
        raise ValueError(f"This MRD does not identify a {sequence_name.upper()} acquisition.")
    if run.status != "completed" and not allow_partial:
        return None
    params = run.header.user_parameters
    metadata = {item.name: item.value for item in params.user_parameter_double}
    values = {item.name: item.value for item in params.user_parameter_long}
    matrix = run.header.encoding[0].encoded_space.matrix_size
    try:
        fov = tuple(metadata[_PREFIX + "fov_" + axis + "_m"] for axis in ("read", "ph1", "ph2"))
        requested_dwell = metadata[_PREFIX + "requested_dwell_s"]
        averages = values[_PREFIX + "averages"]
    except KeyError as error:
        raise ValueError(f"Missing RARE reconstruction metadata: {error}") from error

    rows = []
    samples = []
    dwell = requested_dwell
    excluded_flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA
    if sequence_name == "dwi":
        excluded_flags |= _NAVIGATION_FLAG
    for adc in run.acquisitions:
        if adc.head.flags & excluded_flags:
            continue
        idx = adc.head.idx
        coordinates = (idx.average, idx.kspace_encode_step_2, idx.kspace_encode_step_1)
        if (any(value is None for value in coordinates) or adc.data.shape != (1, matrix.x)
                or adc.trajectory.shape != (3, matrix.x) or not np.all(np.isfinite(adc.trajectory))):
            raise ValueError("Invalid RARE image window metadata or trajectory.")
        window_dwell = effective_dwell_s(adc)
        if samples and dwell != window_dwell:
            raise ValueError("RARE image windows must share one effective dwell.")
        dwell = window_dwell
        samples.append(adc.data[0])
        rows.append((2, *coordinates))
    data = np.stack(samples) if samples else np.empty((0, matrix.x), dtype=complex)
    return reconstruct_rare(
        data, np.asarray(rows, dtype=int).reshape(-1, 4),
        matrix=(matrix.x, matrix.y, matrix.z), n_averages=averages,
        fov_m=fov, requested_dwell_s=requested_dwell, dwell_s=dwell,
    )
