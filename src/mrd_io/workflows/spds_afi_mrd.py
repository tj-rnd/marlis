"""Store interleaved single-point AFI and its transmission map in one MRD v2."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import NDArray

from acquisition_run import run_acquisition
from control_system.interface import AdcWindow, Controller
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from mrd_io.map_revisions import is_map_revision
from sequences.spds.reconstruction import reconstruct_spds_image
from sequences.spds.spds_afi import SpdsAfiPlan, analyze_spds_afi


_NAME = "spds_afi"
_ENCODING = "qa.spds_afi.v1"
_PRODUCT = "qa.spds_afi.product"
_UNIT = "qa.spds_afi.units"
_PRODUCTS = ("after_long_tr", "after_short_tr", "b1_plus")
_UNITS = ("mV", "mV", "T")
_TYPES = (mrd.ImageType.COMPLEX, mrd.ImageType.COMPLEX, mrd.ImageType.REAL)
_DTYPES = (np.complex64, np.complex64, np.float32)


@dataclass(frozen=True)
class SpdsAfiResult:
    images: tuple[NDArray[np.complex64], ...]
    b1_t: NDArray[np.float32] | None
    fov_m: tuple[float, float, float]
    tr_s: tuple[float, float]
    status: str
    dwell_s: float | None


def _header(plan: SpdsAfiPlan, sign: int, threshold_fraction: float) -> mrd.Header:
    nx, ny, nz = plan.matrix_xyz
    x_mm, y_mm, z_mm = (length * 1000 for length in plan.fov_m)
    space = mrd.EncodingSpaceType(
        matrix_size=mrd.MatrixSizeType(x=nx, y=ny, z=nz),
        field_of_view_mm=mrd.FieldOfViewMm(x=x_mm, y=y_mm, z=z_mm),
    )
    limits = mrd.EncodingLimitsType(
        kspace_encoding_step_0=mrd.LimitType(maximum=nx - 1, center=nx // 2),
        kspace_encoding_step_1=mrd.LimitType(maximum=ny - 1, center=ny // 2),
        kspace_encoding_step_2=mrd.LimitType(maximum=nz - 1, center=nz // 2),
        contrast=mrd.LimitType(maximum=1),
        average=mrd.LimitType(maximum=plan.n_scans - 1),
    )
    definitions = plan.sequence.definitions
    metadata = {
        "matrix_xyz": plan.matrix_xyz,
        "fov_m_xyz": plan.fov_m,
        "tr_s": plan.tr_s,
        "delay_s": plan.delay_s,
        "rf_duration_s": plan.rf_duration_s,
        "nominal_flip_deg": plan.flip_deg,
        "rf_phase_rad": 0.0,
        "spoiler_cycles": definitions["SpoilerCycles"],
        "spoiler_duration_s": definitions["SpoilerDuration"],
        "spoiler_extent_m": definitions["SpoilerExtent"],
        "n_dummies": definitions["DummyPairs"],
        "frequency_offset_hz": plan.freq_offset,
        "gamma_hz_per_t": plan.gamma_hz_per_t,
        "threshold_fraction": threshold_fraction,
        "spectrum_to_rf_sign": sign,
        "requested_dwell_s": plan.dwell_s,
        "scans_per_contrast": plan.n_scans,
        "points_per_scan": len(plan.indices_zyx),
        "encoding_sample": 0,
        "counters": "contrast=0 after long TR, 1 after short TR; average=scan; user[0]=X; kspace steps 1/2=Y/Z",
        "trajectory": "Nominal XYZ cycles per metre referenced to RF center",
        "coordinates": "Scanner XYZ, centered voxel grid, array axes channel/Z/Y/X",
        "field": "B1+ magnitude of the excitation pulse in teslas using the short-TR AFI approximation",
    }
    return mrd.Header(
        measurement_information=mrd.MeasurementInformationType(measurement_id=str(uuid4()), sequence_name=_NAME),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[tr * 1000 for tr in plan.tr_s],
            t_e=[plan.delay_s * 1000],
            flip_angle_deg=[plan.flip_deg],
        ),
        encoding=[mrd.EncodingType(encoded_space=space, recon_space=space, encoding_limits=limits,
                                   trajectory=mrd.Trajectory.CARTESIAN)],
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_ENCODING, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )


def _image(data: NDArray, index: int, plan: SpdsAfiPlan) -> mrd.Image:
    axes = np.eye(3, dtype=np.float32)
    times = (plan.tr_s[1 - index],) if index < 2 else plan.tr_s
    return mrd.Image(
        head=mrd.ImageHeader(
            image_type=_TYPES[index], image_index=index, image_series_index=index,
            contrast=index if index < 2 else None,
            field_of_view=np.asarray(plan.fov_m, dtype=np.float32) * 1000,
            position=np.zeros(3, dtype=np.float32),
            col_dir=axes[0], line_dir=axes[1], slice_dir=axes[2],
        ),
        data=np.ascontiguousarray(data[None], dtype=_DTYPES[index]),
        meta={
            _PRODUCT: [mrd.ImageMetaValue.String(_PRODUCTS[index])],
            _UNIT: [mrd.ImageMetaValue.String(_UNITS[index])],
            "qa.spds_afi.coordinates": [mrd.ImageMetaValue.String("Scanner XYZ")],
            "qa.spds_afi.preceding_tr_s": [mrd.ImageMetaValue.Float64(tr) for tr in times],
        },
    )


def run_spds_afi_mrd(
    controller: Controller, path: str | Path, *, plan: SpdsAfiPlan, spectrum_to_rf_sign: int,
    threshold_fraction: float = .10, on_window: Callable[[int, int], None] | None = None,
) -> SpdsAfiResult:
    """Archive ADC windows as received and reconstruct the two images on completion."""
    if spectrum_to_rf_sign not in (-1, 1) or isinstance(spectrum_to_rf_sign, (bool, np.bool_)):
        raise ValueError("SPDS AFI requires a verified spectrum-to-RF sign.")
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("SPDS AFI mask threshold must be in [0, 1).")

    points = len(plan.indices_zyx)
    total = 2 * points * plan.n_scans
    header = _header(plan, spectrum_to_rf_sign, threshold_fraction)
    with MrdWriter(path, header, expected_windows=total) as writer:
        def receive(window: AdcWindow) -> None:
            pair, contrast = divmod(window.index, 2)
            average, point = divmod(pair, points)
            z, y, x = map(int, plan.indices_zyx[point])
            counters = mrd.EncodingCounters(
                contrast=contrast, average=average, kspace_encode_step_1=y, kspace_encode_step_2=z, user=[x],
            )
            gradient = plan.kspace_xyz[point] / plan.delay_s
            first = plan.delay_s + (window.dwell_s - plan.dwell_s) / 2
            trajectory = gradient[:, None] * np.array([first, first + window.dwell_s])
            writer.append_window(window.index, window.samples[None], dwell_s=window.dwell_s,
                                 counters=counters, trajectory=trajectory)
            if on_window is not None:
                on_window(window.index + 1, total)

        run = run_acquisition(controller, plan.sequence, on_window=receive)
        if run.outcome.status != "completed":
            raise RuntimeError(f"{run.outcome.detail or 'SPDS AFI acquisition failed.'} Partial MRD at {path}")
        dwell = run.windows[0].dwell_s
        if len(run.windows) != total or any(window.dwell_s != dwell for window in run.windows):
            raise ValueError(f"SPDS AFI requires all planned windows at a common effective dwell. Partial MRD at {path}")

        samples = np.stack([window.samples for window in run.windows]).astype(np.complex64)
        images = tuple(
            reconstruct_spds_image(
                samples[index::2], indices_zyx=plan.indices_zyx, matrix_xyz=plan.matrix_xyz,
                spectrum_to_rf_sign=spectrum_to_rf_sign,
            ).astype(np.complex64)
            for index in range(2)
        )
        for index, image in enumerate(images):
            writer.append_image(_image(image, index, plan))
        b1_t = analyze_spds_afi(
            *images, tr_s=plan.tr_s, rf_duration_s=plan.rf_duration_s,
            gamma_hz_per_t=plan.gamma_hz_per_t, threshold_fraction=threshold_fraction,
        )
        writer.append_image(_image(b1_t, 2, plan))
        writer.finish("completed")
    return read_spds_afi_mrd(path)


def _image_meta(image: mrd.Image, key: str) -> str:
    values = image.meta.get(key, [])
    if len(values) != 1:
        raise ValueError(f"Expected one SPDS AFI derived image metadata entry for {key}.")
    return values[0].value


def read_spds_afi_mrd(path: str | Path | MrdRun) -> SpdsAfiResult:
    """Read the archived AFI images and expose the map only for a complete run."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info, params = run.header.measurement_information, run.header.user_parameters
    if info is None or info.sequence_name != _NAME or params is None:
        raise ValueError("This MRD does not identify an SPDS AFI acquisition.")
    rows = [record.value for record in params.user_parameter_string if record.name == _ENCODING]
    if len(rows) != 1:
        raise ValueError("Expected one SPDS AFI encoding record.")
    try:
        meta = json.loads(rows[0])
        fov = tuple(float(value) for value in meta["fov_m_xyz"])
        tr_s = tuple(float(value) for value in meta["tr_s"])
        matrix_xyz = tuple(meta["matrix_xyz"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid SPDS AFI encoding metadata.") from error
    original = tuple(image for image in run.images if not is_map_revision(image))
    if (len(fov) != 3 or len(tr_s) != 2 or len(matrix_xyz) != 3
            or any(type(size) is not int or size < 1 for size in matrix_xyz)
            or not np.all(np.isfinite((*fov, *tr_s))) or min(fov) <= 0 or not 0 < tr_s[0] < tr_s[1]
            or len(original) > 3):
        raise ValueError("Invalid SPDS AFI image geometry or repetition times.")

    images = []
    b1_t = None
    shape = (1, *reversed(matrix_xyz))
    field_of_view_mm = np.asarray(fov, dtype=np.float32) * 1000
    for index, image in enumerate(original):
        if (image.data.shape != shape or image.data.dtype != _DTYPES[index]
                or image.head.image_type != _TYPES[index] or image.head.image_index != index
                or not np.array_equal(image.head.field_of_view, field_of_view_mm)
                or _image_meta(image, _PRODUCT) != _PRODUCTS[index]
                or _image_meta(image, _UNIT) != _UNITS[index]):
            raise ValueError("Unexpected SPDS AFI image or geometry.")
        if index < 2:
            images.append(image.data[0])
        elif run.status == "completed":
            b1_t = image.data[0]
    if run.status == "completed" and (len(images) != 2 or b1_t is None):
        raise ValueError("The completed SPDS AFI MRD is missing images or its B1+ map.")
    dwell = effective_dwell_s(run.acquisitions[0]) if run.acquisitions else None
    return SpdsAfiResult(tuple(images), b1_t, fov, tr_s, run.status, dwell)
