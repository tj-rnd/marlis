"""Persist one DWI series and replay its apparent diffusion coefficient map."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np

from acquisition_run import run_acquisition
from control_system.interface import Controller
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from sequences.dwi.adc import AdcMap, AdcWeighting, fit_adc_map
from sequences.rare.rare import RareReconstruction, reconstruct_rare


_METADATA = "qa.adc.series"


@dataclass(frozen=True)
class AdcImage:
    central_b: float
    reconstruction: RareReconstruction
    dwell_s: float


def _image(plan, windows, central_b, matrix, averages, fov, requested_dwell):
    if not windows:
        raise ValueError("An ADC weighting must contain received windows.")
    dwell = effective_dwell_s(windows[0])
    rows, samples = [], []
    for window in windows:
        if effective_dwell_s(window) != dwell:
            raise ValueError("The DWI series requires a common effective dwell.")
        if window.head.flags & (mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA):
            continue
        idx = window.head.idx
        rows.append((2, idx.average, idx.kspace_encode_step_2, idx.kspace_encode_step_1))
        samples.append(window.data[0])
    reconstruction = reconstruct_rare(
        np.stack(samples), np.asarray(rows), matrix=matrix, n_averages=averages,
        fov_m=fov, requested_dwell_s=requested_dwell, dwell_s=dwell,
    )
    if plan is not None and not np.array_equal(reconstruction.repetitions > 0, plan):
        raise ValueError("The received DWI lines do not match the planned phase mask.")
    return AdcImage(central_b, reconstruction, dwell)


def run_adc_mrd(
    controller: Controller, path: str | Path, *, series: tuple[AdcWeighting, ...],
    on_window: Callable[[int, int], None] | None = None,
    on_image: Callable[[int, AdcImage], None] | None = None,
) -> tuple[tuple[AdcImage, ...], AdcMap]:
    """Write windows incrementally, report completed images, and fit the reopened series."""
    if len(series) < 2:
        raise ValueError("ADC mapping requires at least two DWI weightings.")
    write_dwi_series_mrd(controller, path, series=series, on_window=on_window, on_image=on_image)
    images, adc = read_adc_mrd(path)
    if adc is None:
        raise RuntimeError("Could not reconstruct the complete ADC map.")
    return images, adc


def write_dwi_series_mrd(
    controller, path, *, series, sequence_name="adc_map", fit_description=None,
    entries_metadata=None, series_metadata=None, on_window=None, on_image=None,
):
    """Write a grouped DWI acquisition incrementally, with a per-volume callback."""
    first = series[0].plan
    geometry = first.sequence.definitions
    matrix = tuple(map(int, geometry["Matrix"]))
    fov = tuple(geometry["FOV"])
    dwell = geometry["DwellTime"]
    axes = geometry["Axes"]
    averages = int(geometry["Averages"])
    entries = []
    trajectories = []
    for index, weighting in enumerate(series):
        plan = weighting.plan
        definitions = plan.sequence.definitions
        if (not np.array_equal(plan.mask, first.mask)
                or not np.array_equal(plan.window_order, first.window_order)
                or any(not np.array_equal(definitions[key], geometry[key])
                       for key in ("Matrix", "FOV", "DwellTime", "Averages", "Axes"))):
            raise ValueError("All DWI weightings must have matching image geometry and sampling.")
        rows = plan.window_order
        lines = rows[(rows[:, 0] == 2) & (rows[:, 1] == 0), 2:]
        entries.append({
            "preparation_b_s_per_mm2": definitions["PreparationB_s_per_mm2"], "central_b": weighting.central_b,
            "direction_xyz": definitions["DiffusionDirection"].tolist(),
            "b_matrices_xyz_s_per_mm2": plan.b_matrices_s_per_mm2.tolist(),
            "echo_times_s": plan.echo_times_s.tolist(),
            "phase_indices_ph2_ph1": lines.tolist(),
            "amplitude_mt_per_m": definitions["DiffusionAmplitude_mT_per_m"],
            "window_count": len(rows),
            **(entries_metadata[index] if entries_metadata is not None else {}),
        })
        coordinates, *_ = plan.sequence.calculate_kspace()
        trajectory = coordinates[["xyz".index(axis) for axis in axes]].reshape(3, len(rows), matrix[0])
        trajectories.append(trajectory)
    metadata = {
        **(series_metadata or {}),
        "version": 1, "weightings": entries, "fov_m": fov, "axes": axes,
        "averages": averages, "requested_dwell_s": dwell, "phase_mask": first.mask.tolist(),
        "b_model": geometry["BModel"], "trajectory": "Nominal, cycles/m, read/ph1/ph2",
        "fit": fit_description or "Caliber reference mask; log magnitude OLS with free intercept; nominal central-line b",
    }
    space = mrd.EncodingSpaceType(
        matrix_size=mrd.MatrixSizeType(x=matrix[0], y=matrix[1], z=matrix[2]),
        field_of_view_mm=mrd.FieldOfViewMm(x=fov[0]*1000, y=fov[1]*1000, z=fov[2]*1000),
    )
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=sequence_name,
        ),
        encoding=[mrd.EncodingType(encoded_space=space, recon_space=space, trajectory=mrd.Trajectory.CARTESIAN)],
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[geometry["TR"] * 1000], diffusion_dimension=mrd.DiffusionDimension.SET,
        ),
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA if sequence_name == "adc_map" else "qa.rapid.series",
                                        value=json.dumps(metadata, allow_nan=False, separators=(",", ":"))),
        ]),
    )
    total = sum(entry["window_count"] for entry in entries)
    offset = 0
    with MrdWriter(path, header, expected_windows=total) as writer:
        for index, weighting in enumerate(series):
            def receive(window):
                kind, average, ph2, ph1 = map(int, weighting.plan.window_order[window.index])
                if kind == 0:
                    counters = mrd.EncodingCounters(set=index)
                    flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
                else:
                    counters = mrd.EncodingCounters(set=index, average=average, kspace_encode_step_1=ph1,
                                                    kspace_encode_step_2=ph2)
                    flags = mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA if kind == 1 else mrd.AcquisitionFlags(0)
                writer.append_window(
                    offset + window.index, window.samples[np.newaxis], dwell_s=window.dwell_s,
                    counters=counters, flags=flags,
                    trajectory=trajectories[index][:, window.index] if kind == 2 else None,
                )
                if on_window is not None:
                    on_window(offset + window.index + 1, total)

            acquired = run_acquisition(controller, weighting.plan.sequence, on_window=receive)
            if acquired.outcome.status != "completed":
                writer.finish("failed")
                raise RuntimeError(f"{acquired.outcome.detail or 'DWI acquisition failed.'} Partial MRD: {path}")
            offset += len(acquired.windows)
            if on_image is not None:
                window_dwell = acquired.windows[0].dwell_s
                if any(window.dwell_s != window_dwell for window in acquired.windows):
                    raise ValueError("The DWI series requires a common effective dwell.")
                image = reconstruct_rare(
                    np.stack([w.samples for w in acquired.windows]).astype(np.complex64),
                    weighting.plan.window_order, matrix=matrix, n_averages=averages,
                    fov_m=fov, requested_dwell_s=dwell, dwell_s=window_dwell,
                )
                writer.flush()
                on_image(index, AdcImage(weighting.central_b, image, window_dwell))
        writer.finish("completed")


def read_dwi_series_mrd(path, *, sequence_name="adc_map"):
    """Read received volumes and retain their acquisition status and protocol metadata."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    params = run.header.user_parameters
    if info is None or info.sequence_name != sequence_name or params is None or len(run.header.encoding) != 1:
        raise ValueError(f"This MRD does not identify a {sequence_name} series.")
    key = _METADATA if sequence_name == "adc_map" else "qa.rapid.series"
    records = [p.value for p in params.user_parameter_string if p.name == key]
    if len(records) != 1:
        raise ValueError("Expected one ADC series metadata record.")
    metadata = json.loads(records[0])
    if metadata["version"] != 1:
        raise ValueError("Unsupported ADC series metadata.")
    size = run.header.encoding[0].encoded_space.matrix_size
    matrix = (size.x, size.y, size.z)
    images = []
    offset = 0
    for index, entry in enumerate(metadata["weightings"]):
        count = entry["window_count"]
        windows = run.acquisitions[offset:offset + count]
        if len(windows) != count:
            break
        if any(window.head.idx.set != index or window.data.shape != (1, size.x) for window in windows):
            raise ValueError("Invalid ADC series window grouping.")
        images.append(_image(np.asarray(metadata["phase_mask"]), windows, entry["central_b"], matrix,
                             metadata["averages"], tuple(metadata["fov_m"]), metadata["requested_dwell_s"]))
        offset += count
    if run.status != "completed":
        return tuple(images), metadata, run.status
    if (len(images) != len(metadata["weightings"]) or offset != len(run.acquisitions)
            or any(image.dwell_s != images[0].dwell_s for image in images)):
        raise ValueError("A complete DWI series must contain all weightings at the same effective dwell.")
    return tuple(images), metadata, run.status


def read_adc_mrd(path: str | Path) -> tuple[tuple[AdcImage, ...], AdcMap | None]:
    """Recover completed DWI images and fit ADC only for a complete acquisition."""
    images, _, status = read_dwi_series_mrd(path)
    if status != "completed":
        return images, None
    fit_order = sorted(images, key=lambda image: image.central_b)
    adc = fit_adc_map([image.reconstruction.image for image in fit_order], [image.central_b for image in fit_order])
    return tuple(images), adc
