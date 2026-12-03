"""Adapt MaRLIS Cartesian MRD volumes and QC to standalone REDEEM-CORE."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event

import mrd
import numpy as np
from numpy.typing import NDArray

from mrd_io import MrdRun, effective_dwell_s, read_mrd
from sequences.rare.rare import RareReconstruction

from .resources import SnrawareResource, require_redeem, resolve_resource


MIN_READOUT_SAMPLES = 16


@dataclass(frozen=True)
class NormalizationQC:
    readout_magnitude: NDArray
    mean_magnitude: NDArray
    fitted_mean_magnitude: NDArray
    relative_profile: NDArray
    holdout_profile: NDArray | None
    holdout_rms_before: NDArray | None
    holdout_rms_after: NDArray | None
    holdout_normalized: NDArray | None
    sigma_image: float
    measured_fraction: float
    noise_count: int
    fit_at_bound: bool
    warnings: tuple[str, ...]
    redeem_background: dict | None = None
    background_roi_magnitude: NDArray | None = None


@dataclass(frozen=True)
class DenoisingQC:
    residual_middle: NDArray
    slice_index: int
    correlation: tuple[float | None, ...]
    moran_i: tuple[float | None, ...]
    rms: NDArray
    relative_l2: float | None
    warnings: tuple[str, ...]
    run_id: str | None
    inference_seconds: float | None
    redeem_measures: dict | None = None


@dataclass(frozen=True)
class SnrawareQC:
    normalization: NormalizationQC
    denoising: DenoisingQC


@dataclass(frozen=True)
class SnrawareResult:
    """Denoised image and q-corrected model input in QA coordinates and acquisition units."""

    image: NDArray
    qc: SnrawareQC
    q_corrected: NDArray | None = None


def _volume_source(run, weighting, shape, *, allow_completed_weighting=False):
    info = run.header.measurement_information
    params = run.header.user_parameters
    if info is None or not info.measurement_id or params is None:
        raise ValueError("SNRAware requires a complete QA MRD acquisition with a measurement ID.")
    partial_adc = (allow_completed_weighting and info.sequence_name == "adc_map"
                   and type(weighting) is int and run.status in ("unclosed", "failed"))
    if run.status != "completed" and not partial_adc:
        raise ValueError("SNRAware requires a complete QA MRD acquisition with a measurement ID.")
    if len(run.header.encoding) != 1:
        raise ValueError("SNRAware requires one Cartesian encoding.")
    encoding, = run.header.encoding
    size = encoding.encoded_space.matrix_size
    fov_mm = encoding.encoded_space.field_of_view_mm
    fov_xyz_mm = np.asarray((fov_mm.x, fov_mm.y, fov_mm.z), dtype=float)
    if (encoding.trajectory != mrd.Trajectory.CARTESIAN or size != encoding.recon_space.matrix_size
            or shape != (size.z, size.y, size.x) or not np.all(np.isfinite(fov_xyz_mm) & (fov_xyz_mm > 0))):
        raise ValueError("The QA MRD does not match the reconstructed Cartesian geometry.")

    records = {item.name: item.value for item in params.user_parameter_string}
    if info.sequence_name in ("rare", "dwi") and weighting is None:
        values = {item.name: item.value for item in params.user_parameter_long}
        averages = values.get("qa.rare.averages")
        mask_text = records.get("qa.rare.phase_mask", "")
        if len(mask_text) != size.z * size.y or set(mask_text) - {"0", "1"}:
            raise ValueError("The QA MRD is missing a valid phase mask.")
        mask = (np.frombuffer(mask_text.encode("ascii"), dtype="S1") == b"1").reshape(shape[:2])
        windows = run.acquisitions
    elif info.sequence_name in ("adc_map", "rapid") and type(weighting) is int:
        key = "qa.adc.series" if info.sequence_name == "adc_map" else "qa.rapid.series"
        metadata = json.loads(records.get(key, "{}"))
        entries = metadata.get("weightings", ())
        if metadata.get("version") != 1 or not 0 <= weighting < len(entries):
            raise ValueError("The QA MRD series does not identify the requested weighting.")
        counts = [item.get("window_count") for item in entries]
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("The QA MRD series has invalid weighting boundaries.")
        planned = sum(counts)
        recorded = len(run.acquisitions)
        if recorded > planned or (not partial_adc and recorded != planned):
            raise ValueError("The QA MRD series has invalid weighting boundaries.")
        start = sum(counts[:weighting])
        stop = start + counts[weighting]
        if stop > recorded:
            raise ValueError("The requested ADC Map weighting has incomplete acquired windows.")
        windows = run.acquisitions[start:stop]
        if any(window.head.idx is None or window.head.idx.set != weighting for window in windows):
            raise ValueError("The QA MRD windows do not match the requested weighting.")
        averages = metadata.get("averages")
        mask = np.asarray(metadata.get("phase_mask"))
    else:
        raise ValueError("SNRAware requires RARE, DWI, or a weighting from a complete ADC or RAPID run.")
    if (type(averages) is not int or averages < 1 or mask.shape != shape[:2]
            or mask.dtype != np.bool_ or not mask.any() or averages * mask.sum() > len(windows)):
        raise ValueError("The QA MRD has invalid Cartesian sampling or average counts.")
    return info.measurement_id, windows, fov_xyz_mm, averages, mask


def _matching_noise_and_lattice(windows, fov_xyz_mm, averages, mask, reconstruction):
    shape = np.array(reconstruction.kspace.shape)
    z_count, y_count, x_count = shape
    spacing = 1000 / fov_xyz_mm[::-1]
    steps = spacing.copy()
    phase_sign_known = np.zeros(2, dtype=bool)
    readout_bins = np.arange(x_count) - x_count // 2
    flags = mrd.AcquisitionFlags
    counts = np.zeros(mask.shape, dtype=int)
    seen = set()
    summed = np.zeros(reconstruction.kspace.shape, dtype=np.complex128)
    noise = []
    dwell = None
    anchor = None
    for window in windows:
        head = window.head
        if head.flags == flags.IS_DUMMYSCAN_DATA:
            continue
        if (window.data.shape != (1, x_count) or tuple(head.channel_order) != (0,)
                or head.discard_pre or head.discard_post or head.encoding_space_ref
                or head.center_sample not in (None, x_count // 2) or window.phase is not None):
            raise ValueError("SNRAware requires matched single-channel imaging and noise readouts.")
        effective = effective_dwell_s(window)
        if dwell is None:
            dwell = effective
        if dwell != effective:
            raise ValueError("SNRAware requires the noise and image readouts to share the effective dwell.")
        if head.flags == flags.IS_NOISE_MEASUREMENT:
            if np.size(window.trajectory):
                raise ValueError("SNRAware requires unencoded noise windows.")
            noise.append(window.data[0])
            continue

        idx = head.idx
        row = (idx.average, idx.kspace_encode_step_2, idx.kspace_encode_step_1)
        limits = (averages, z_count, y_count)
        if (head.flags != flags(0) or any(v is None or not 0 <= v < n for v, n in zip(row, limits))
                or any(getattr(idx, key) not in (None, 0) for key in ("slice", "contrast", "phase", "repetition", "segment"))
                or any(idx.user) or row in seen):
            raise ValueError("SNRAware found an unsupported or duplicate Cartesian imaging window.")
        _, z, y = row
        trajectory = window.trajectory
        if not mask[z, y] or trajectory.shape != (3, x_count) or not np.isfinite(trajectory).all():
            raise ValueError("SNRAware requires sampled lines with a finite Cartesian trajectory.")
        modes = trajectory[::-1].astype(float)
        indices = np.array([z, y])
        coordinates = modes[:2, 0]
        if anchor is None:
            anchor = (indices, coordinates, modes[2, x_count // 2])
            steps[2] *= np.sign(modes[2, -1] - modes[2, 0])
        base_indices, base_coordinates, center_x = anchor
        delta = indices - base_indices
        discovered = np.flatnonzero((delta != 0) & ~phase_sign_known)
        steps[discovered] *= np.sign((coordinates - base_coordinates)[discovered] / delta[discovered])
        phase_sign_known[discovered] = True
        expected = np.empty_like(modes)
        expected[:2] = (base_coordinates + steps[:2] * delta)[:, None]
        expected[2] = center_x + steps[2] * readout_bins
        # The FOV fixes the bin spacing. Tolerate float32 serialization of the trajectory.
        if (steps == 0).any() or not (np.abs(modes - expected) <= spacing[:, None] * 1e-4).all():
            raise ValueError("SNRAware requires a fixed signed Cartesian lattice on the native FOV.")
        seen.add(row)
        counts[z, y] += 1
        summed[z, y] += window.data[0]

    if not noise:
        raise ValueError("SNRAware requires at least one matching noise window in the acquisition.")
    if (not np.array_equal(counts, averages * mask) or not np.array_equal(counts, reconstruction.repetitions)
            or not np.allclose(summed / np.maximum(counts, 1)[..., None], reconstruction.kspace,
                               rtol=1e-12, atol=1e-12)):
        raise ValueError("The reconstruction does not match the QA MRD sampling and averaged readouts.")
    base_indices, base_coordinates, center_x = anchor
    phase_centers = base_coordinates - steps[:2] * (base_indices - shape[:2] // 2)
    lattice = {
        "step_cycles_per_m_zyx": tuple(steps.tolist()),
        "center_cycles_per_m_zyx": (*phase_centers.tolist(), float(center_x)),
    }
    return np.stack(noise), lattice


def centered_fft_reflection_indices(length: int) -> NDArray:
    """Map centered FFT bins to IFFT bins, keeping the even-axis Nyquist bin fixed."""
    return (2 * (length // 2) - np.arange(length)) % length


def _map_prediction_to_qa(model_output, sigma, lattice):
    steps = lattice["step_cycles_per_m_zyx"]
    centers = lattice["center_cycles_per_m_zyx"]
    # Restore the global acquisition scale while retaining the readout q correction.
    restored = model_output.astype(np.complex128) * sigma
    axes = []
    for axis, (length, step, center) in enumerate(zip(restored.shape, steps, centers, strict=True)):
        if center:
            position_m = (np.arange(length) - length // 2) / length / abs(step)
            phase = np.exp(-2j * np.pi * (center * position_m))
            broadcast_shape = [1] * restored.ndim
            broadcast_shape[axis] = length
            restored *= phase.reshape(broadcast_shape)
        # MaRLIS displays the centered forward FFT on all three array axes.
        axes.append(centered_fft_reflection_indices(length) if step > 0 else np.arange(length))
    return restored[np.ix_(*axes)]


def _roi_magnitude(plane: NDArray) -> NDArray:
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude = np.abs(plane).astype(np.float32)
    if not np.all(np.isfinite(magnitude)):
        raise ValueError("SNRAware background ROI magnitude is outside the float32 range.")
    return magnitude


def background_roi_reference(
    run: MrdRun, image: NDArray, kspace: NDArray, slice_index: int, *, weighting: int | None = None,
) -> NDArray:
    """Return one unnormalized REDEEM-order magnitude slice for archived QC."""
    shape = image.shape
    if len(shape) != 3 or shape != kspace.shape or not np.iscomplexobj(image):
        raise ValueError("SNRAware background ROI requires matching native complex image and k-space arrays.")
    if (not isinstance(slice_index, (int, np.integer)) or isinstance(slice_index, (bool, np.bool_))
            or not 0 <= slice_index < shape[0]):
        raise ValueError("SNRAware background ROI slice is outside the image.")
    _, windows, fov_xyz_mm, averages, mask = _volume_source(
        run, weighting, shape, allow_completed_weighting=True,
    )
    reconstruction = RareReconstruction(kspace=kspace, image=image, repetitions=averages * mask,
                                        fov_m=tuple(fov_xyz_mm / 1000))
    _, lattice = _matching_noise_and_lattice(windows, fov_xyz_mm, averages, mask, reconstruction)
    steps = lattice["step_cycles_per_m_zyx"]
    # The nominal phase ramp has no effect on magnitude. Align only the FFT signs.
    indices = [centered_fft_reflection_indices(length) if step > 0 else np.arange(length)
               for length, step in zip(shape, steps, strict=True)]
    return _roi_magnitude(image[indices[0][slice_index]][np.ix_(indices[1], indices[2])])


def _normalization_qc(redeem, noise, fit, sigma_image, measured_fraction, raw, submitted):
    warnings = [noise.metadata["warning"]]
    if measured_fraction < 1:
        warnings.append("Unmeasured phase lines are zero-filled. The model's noise scaling is exploratory for this sampling mask.")
    histogram = reference = None
    depth, height, width = raw.data.shape
    if min(height, width) >= 16:
        roi = redeem.select_background_roi(raw, depth // 2)
        measured = redeem.background_histograms(submitted, roi, pool_volume=True)
        if measured.status == "available":
            histogram = dict(measured.values)
            reference = _roi_magnitude(raw.data[roi.slice_index])
    return NormalizationQC(
        abs(fit.readout_images), fit.mean_magnitude, np.asarray(fit.fit["expected_mean_magnitude"]),
        fit.relative_profile, None, None, None, None, sigma_image, measured_fraction,
        len(noise.readouts), fit.fit["parameter_at_search_bound"], tuple(warnings), histogram,
        background_roi_magnitude=reference,
    )


def _denoising_qc(redeem, result):
    pair = result.denoising_pair
    original = pair.input_image.data.astype(np.complex128)
    residual = original - pair.output_image.data
    middle = residual.shape[0] // 2
    measures = dict(redeem.residual_qc(pair).values)
    metrics = measures["full"]
    size = np.linalg.norm(original)
    details = result.provenance["denoising"]
    warnings = (("The model assumes unit component noise. This acquisition uses exploratory SNR calibration.",)
                if details.get("input_warning") else ())
    return DenoisingQC(
        residual[middle].copy(), middle, tuple(metrics["correlation"]["per_slice"]),
        tuple(metrics["moran_i"]["per_slice"]), np.sqrt(np.mean(abs(residual)**2, axis=(1, 2))),
        float(np.linalg.norm(residual) / size) if size else None, warnings,
        details["execution"].get("run_id"), details["worker"].get("seconds"), measures,
    )


def _state_directory(measurement_id, weighting):
    user_data = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share")
    state_root = Path(os.getenv("QA_SNRAWARE_STATE_DIR") or user_data / "QA" / "snraware")
    key = sha256(measurement_id.encode()).hexdigest()
    return state_root / "redeem-dev40" / key / ("volume" if weighting is None else f"weighting-{weighting:03d}")


@contextmanager
def _exclusive_run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("A local SNRAware process is already handling this volume.") from error
        yield


def _run_snraware(image, directory, cancel, progress, resource):
    redeem = require_redeem()
    method, runtime = resource.build_runtime()
    key = sha256(resource.cache_key.encode()).hexdigest()[:24]
    directory = directory / key
    with _exclusive_run(directory):
        if method == "snraware_ssh":
            return redeem.denoise_snraware_ssh(
                image, runtime=runtime, allow_unverified_input=True, cancel=cancel, progress=progress,
            )
        if method != "snraware":
            raise ValueError("The selected resource does not support SNRAware.")
        if (directory / "validation.json").is_file():
            return redeem.load_snraware_result(
                image, runtime=runtime, run_directory=directory, allow_unverified_input=True,
            )
        return redeem.denoise_snraware(
            image, runtime=runtime, run_directory=directory, allow_unverified_input=True,
            cancel=cancel, progress=progress,
        )


def process_volume(
    run: MrdRun | str | Path,
    reconstruction: RareReconstruction,
    *,
    weighting: int | None = None,
    allow_completed_weighting: bool = False,
    cancel: Event | None = None,
    progress: Callable[[str], None] | None = None,
    resource: SnrawareResource | None = None,
) -> SnrawareResult:
    """Prepare and process one complete 3D Cartesian volume with matching stored noise.

    Pass the closed MRD and its unmodified QA reconstruction. For ADC and RAPID,
    pass the zero-based acquisition-order weighting and reuse the parsed MRD.
    During ADC Map acquisition, allow_completed_weighting permits a complete
    weighting from a partial MRD snapshot. The selected windows must include
    the full planned weighting with its matching noise and Cartesian data.
    REDEEM-CORE prepares the model input and QC. The selected resource receives
    the normalized complex64 image. Tyger state can resume or revalidate its
    matching payload. Both returned images retain the q correction on the
    QA grid and acquisition amplitude scale. Raw MRD bytes are read-only.
    """
    shape = reconstruction.kspace.shape
    if len(shape) != 3 or min(shape[:2]) < 2 or shape[2] < MIN_READOUT_SAMPLES:
        raise ValueError(f"SNRAware requires a 3D volume with at least {MIN_READOUT_SAMPLES} readout samples.")
    redeem = require_redeem()
    from redeem.execution.control import check_cancel

    check_cancel(cancel)
    if not isinstance(run, MrdRun):
        run = read_mrd(run)
    measurement_id, windows, fov_xyz_mm, averages, mask = _volume_source(
        run, weighting, shape, allow_completed_weighting=allow_completed_weighting,
    )
    noise_readouts, lattice = _matching_noise_and_lattice(windows, fov_xyz_mm, averages, mask, reconstruction)
    noise = redeem.NoiseMeasurements(
        readouts=noise_readouts, source_id=measurement_id,
        metadata={
            "origin": "supplied_exploratory", "compatibility_checked": True,
            "preprocessing_confirmation": "Same MRD weighting, readout length, channel, dwell and discard settings.",
            "warning": "Embedded noise flags are available. RF-off and identical analog gain are unverified.",
        },
    )
    if progress is not None:
        progress("SNRAware · fitting the acquisition noise profile")
    fit = redeem.calibrate_noise(noise, include_edge_rolloff=False)
    # A single average follows the exact complex64 MRD2 reader path in REDEEM.
    # Multiple averages retain the higher-precision MaRLIS grid.
    data = reconstruction.kspace.astype(np.complex64) if averages == 1 else reconstruction.kspace
    kspace = redeem.CartesianKSpace(data=data, measured_mask=mask, metadata={"mrd2_cartesian_lattice": lattice})
    fft = redeem.reconstruct_fft(kspace)
    normalized = redeem.normalize_fft_image(kspace, fft, fit)
    average_gain = np.sqrt(averages)
    fraction = float(mask.mean())
    sigma = normalized.metadata["normalization"]["sigma_image"] / average_gain
    normalization = {**normalized.metadata["normalization"], "sigma_image": sigma, "averages": averages}
    image = replace(normalized, data=normalized.data * average_gain,
                    metadata={**normalized.metadata, "normalization": normalization})
    check_cancel(cancel)
    if resource is None:
        resource = resolve_resource()
    try:
        result = _run_snraware(image, _state_directory(measurement_id, weighting), cancel, progress, resource)
    except OSError as error:
        raise RuntimeError("SNRAware could not access its local run files.") from error
    check_cancel(cancel)
    pair = result.denoising_pair
    restored = _map_prediction_to_qa(pair.output_image.data, sigma, lattice)
    q_corrected = _map_prediction_to_qa(pair.input_image.data, sigma, lattice)
    normalization_qc = _normalization_qc(redeem, noise, fit, sigma, fraction, fft.non_denoised, pair.input_image)
    return SnrawareResult(restored, SnrawareQC(normalization_qc, _denoising_qc(redeem, result)),
                          q_corrected=q_corrected)
