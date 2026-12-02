"""Store the two SPDS acquisitions and their native-grid field map in one MRD v2."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import NDArray

from acquisition_run import run_acquisition
from control_system.interface import Controller
from mrd_io import MrdRun, MrdWriter, effective_dwell_s, read_mrd
from mrd_io.map_revisions import is_map_revision
from sequences.spds.reconstruction import analyze_spds, reconstruct_spds_image
from sequences.spds.spds import SpdsPlan


_ENCODING = "qa.spds.v1"
_PRODUCT = "qa.spds.product"
_CARRIER = "qa.spds.reference_frequency_hz"
_PRODUCTS = ("delay_a", "delay_b", "delta_b0")
_UNITS = ("mV", "mV", "T")
_TYPES = (mrd.ImageType.COMPLEX, mrd.ImageType.COMPLEX, mrd.ImageType.REAL)


@dataclass(frozen=True)
class SpdsResult:
    images: tuple[NDArray[np.complex64], ...]
    delta_b0_t: NDArray[np.float32] | None
    fov_m: tuple[float, float, float]
    delays_s: tuple[float, float]
    reference_frequency_hz: float
    status: str
    dwell_s: float | None
    gamma_hz_per_t: float | None = None


def _header(plan, reference_frequency_hz, sign, threshold_fraction):
    matrix, fov = plan.matrix_xyz, plan.fov_m
    space = mrd.EncodingSpaceType(
        matrix_size=mrd.MatrixSizeType(x=matrix[0], y=matrix[1], z=matrix[2]),
        field_of_view_mm=mrd.FieldOfViewMm(x=fov[0]*1000, y=fov[1]*1000, z=fov[2]*1000),
    )
    limits = mrd.EncodingLimitsType(
        kspace_encoding_step_0=mrd.LimitType(maximum=matrix[0]-1, center=matrix[0]//2),
        kspace_encoding_step_1=mrd.LimitType(maximum=matrix[1]-1, center=matrix[1]//2),
        kspace_encoding_step_2=mrd.LimitType(maximum=matrix[2]-1, center=matrix[2]//2),
        contrast=mrd.LimitType(maximum=1),
        average=mrd.LimitType(maximum=plan.n_scans-1),
    )
    metadata = {
        "delays_s": plan.delays_s, "fov_m_xyz": fov, "matrix_xyz": matrix,
        "gamma_hz_per_t": plan.gamma_hz_per_t, "reference_frequency_hz": reference_frequency_hz,
        "spectrum_to_rf_sign": sign, "threshold_fraction": threshold_fraction,
        "requested_dwell_s": plan.dwell_s, "encoding_sample": 0,
        "points_per_scan": len(plan.indices_zyx), "scans_per_contrast": plan.n_scans,
        "counters": "contrast=delay index; average=scan; user[0]=X; kspace steps 1/2=Y/Z",
        "trajectory": "Nominal XYZ cycles per metre referenced to RF center",
        "coordinates": "Scanner XYZ, centered voxel grid, array axes channel/Z/Y/X",
        "field": "Signed spatially unwrapped phase difference relative to the receive carrier; NaN outside the signal mask",
    }
    return mrd.Header(
        measurement_information=mrd.MeasurementInformationType(measurement_id=str(uuid4()), sequence_name="spds"),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[plan.sequences[0].definitions["TR"] * 1000],
            t_e=[delay * 1000 for delay in plan.delays_s],
        ),
        encoding=[mrd.EncodingType(encoded_space=space, recon_space=space, encoding_limits=limits,
                                   trajectory=mrd.Trajectory.CARTESIAN)],
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_ENCODING, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )


def _image(data, index, fov_m, frequency_hz, delays_s):
    axes = np.eye(3, dtype=np.float32)
    meta = {
        _PRODUCT: [mrd.ImageMetaValue.String(_PRODUCTS[index])],
        _CARRIER: [mrd.ImageMetaValue.Float64(frequency_hz)],
        "qa.spds.units": [mrd.ImageMetaValue.String(_UNITS[index])],
        "qa.spds.coordinates": [mrd.ImageMetaValue.String("Scanner XYZ")],
        "qa.spds.delays_s": [mrd.ImageMetaValue.Float64(value) for value in delays_s],
    }
    return mrd.Image(
        head=mrd.ImageHeader(
            image_type=_TYPES[index], image_index=index, image_series_index=index, contrast=index if index < 2 else None,
            field_of_view=np.asarray(fov_m, dtype=np.float32) * 1000, position=np.zeros(3, dtype=np.float32),
            col_dir=axes[0], line_dir=axes[1], slice_dir=axes[2],
        ),
        data=np.ascontiguousarray(data[None]),
        meta=meta,
    )


def run_spds_mrd(
    controller: Controller, path: str | Path, *, plan: SpdsPlan, reference_frequency_hz: float,
    spectrum_to_rf_sign: int, threshold_fraction: float = .10,
    on_window: Callable[[int, int], None] | None = None,
    on_image: Callable[[int, NDArray[np.complex64], float], None] | None = None,
) -> SpdsResult:
    """Use the scanner Larmor value plus the planned offset as the requested carrier."""
    if spectrum_to_rf_sign not in (-1, 1) or isinstance(spectrum_to_rf_sign, (bool, np.bool_)):
        raise ValueError("SPDS requires a verified spectrum-to-RF sign.")
    reference_frequency_hz = float(reference_frequency_hz) + plan.freq_offset
    if not np.isfinite(reference_frequency_hz) or reference_frequency_hz <= 0:
        raise ValueError("SPDS requires a positive receive reference frequency.")
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("SPDS mask threshold must be in [0, 1).")
    images = []
    effective_reference = reference_frequency_hz
    dwell = None
    points = len(plan.indices_zyx)
    per_image = points * plan.n_scans
    total = per_image * 2
    header = _header(plan, reference_frequency_hz, spectrum_to_rf_sign, threshold_fraction)
    with MrdWriter(path, header, expected_windows=total) as writer:
        for contrast, (sequence, delay) in enumerate(zip(plan.sequences, plan.delays_s, strict=True)):
            def receive(window):
                average, point = divmod(window.index, points)
                z, y, x = map(int, plan.indices_zyx[point])
                counter = mrd.EncodingCounters(
                    contrast=contrast, average=average, kspace_encode_step_1=y, kspace_encode_step_2=z, user=[x],
                )
                # The useful gate starts at its programmed time. Use the effective dwell for both sample centres.
                gradient = plan.kspace_xyz[point] / delay
                first = delay + (window.dwell_s - plan.dwell_s) / 2
                trajectory = gradient[:, None] * np.array([first, first + window.dwell_s])
                index = contrast * per_image + window.index
                writer.append_window(index, window.samples[None], dwell_s=window.dwell_s,
                                     counters=counter, trajectory=trajectory)
                if on_window is not None:
                    on_window(index + 1, total)

            run = run_acquisition(controller, sequence, on_window=receive)
            if run.outcome.status != "completed":
                writer.finish("failed")
                raise RuntimeError(f"{run.outcome.detail or 'SPDS acquisition failed.'} Partial MRD at {path}")
            rx_hz = run.outcome.effective_rx_frequency_hz
            actual_reference = reference_frequency_hz if rx_hz is None else float(rx_hz)
            actual_dwell = run.windows[0].dwell_s
            if (not np.isfinite(actual_reference) or actual_reference <= 0
                    or (contrast and actual_reference != effective_reference)
                    or (contrast and actual_dwell != dwell)
                    or any(window.dwell_s != actual_dwell for window in run.windows)):
                raise ValueError(f"SPDS requires a common effective receive frequency and dwell. Partial MRD at {path}")
            dwell, effective_reference = actual_dwell, actual_reference
            samples = np.stack([window.samples for window in run.windows]).astype(np.complex64)
            image = reconstruct_spds_image(
                samples, indices_zyx=plan.indices_zyx, matrix_xyz=plan.matrix_xyz,
                spectrum_to_rf_sign=spectrum_to_rf_sign,
            ).astype(np.complex64)
            images.append(image)
            writer.append_image(_image(image, contrast, plan.fov_m, effective_reference, plan.delays_s))
            if on_image is not None:
                on_image(contrast, image, dwell)

        field = analyze_spds(
            *images, delay_a_s=plan.delays_s[0], delay_b_s=plan.delays_s[1],
            gamma_hz_per_t=plan.gamma_hz_per_t, spectrum_to_rf_sign=spectrum_to_rf_sign,
            threshold_fraction=threshold_fraction,
        ).delta_b0_t.astype(np.float32)
        writer.append_image(_image(field, 2, plan.fov_m, effective_reference, plan.delays_s))
        writer.finish("completed")
    return read_spds_mrd(path)


def _single_meta(image, key):
    values = image.meta.get(key, [])
    if len(values) != 1:
        raise ValueError(f"Missing SPDS derived image metadata {key}.")
    return values[0].value


def read_spds_mrd(path: str | Path | MrdRun) -> SpdsResult:
    """Return stored products and preserve available images on interrupted runs."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info, params = run.header.measurement_information, run.header.user_parameters
    if info is None or info.sequence_name != "spds" or params is None:
        raise ValueError("This MRD does not identify an SPDS acquisition.")
    rows = [record.value for record in params.user_parameter_string if record.name == _ENCODING]
    if len(rows) != 1:
        raise ValueError("Expected one SPDS encoding record.")
    try:
        meta = json.loads(rows[0])
        fov = tuple(float(value) for value in meta["fov_m_xyz"])
        delays = tuple(float(value) for value in meta["delays_s"])
        shape = (1, *reversed(meta["matrix_xyz"]))
        reference = float(meta["reference_frequency_hz"])
        gamma = float(meta["gamma_hz_per_t"]) if "gamma_hz_per_t" in meta else None
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid SPDS encoding metadata.") from error
    if gamma is not None and (not np.isfinite(gamma) or gamma <= 0):
        raise ValueError("Invalid SPDS gyromagnetic ratio.")
    original = tuple(image for image in run.images if not is_map_revision(image))
    if (len(fov) != 3 or len(delays) != 2 or len(shape) != 4 or len(original) > 3
            or not np.all(np.isfinite((*fov, *delays, reference))) or min(fov) <= 0
            or not 0 < delays[0] < delays[1] or reference <= 0):
        raise ValueError("Invalid SPDS image geometry or receive reference.")

    images = []
    field = None
    for index, image in enumerate(original):
        frequency = _single_meta(image, _CARRIER)
        if (image.data.shape != shape or image.head.image_type != _TYPES[index]
                or _single_meta(image, _PRODUCT) != _PRODUCTS[index]
                or _single_meta(image, "qa.spds.units") != _UNITS[index]
                or not np.isfinite(frequency) or frequency <= 0
                or (index and frequency != reference)):
            raise ValueError("Unexpected SPDS derived image or geometry.")
        reference = frequency
        if index < 2:
            images.append(image.data[0])
        elif run.status == "completed":
            field = image.data[0]
    if run.status == "completed" and (len(images) != 2 or field is None):
        raise ValueError("The completed SPDS MRD is missing a reconstructed image or field map.")
    dwell = effective_dwell_s(run.acquisitions[0]) if run.acquisitions else None
    return SpdsResult(tuple(images), field, fov, delays, reference, run.status, dwell, gamma)
