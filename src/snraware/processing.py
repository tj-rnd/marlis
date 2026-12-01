"""Bridge QA Cartesian reconstruction to the SNRAware reference convention."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
from threading import Event

import mrd
import numpy as np
from numpy.typing import NDArray

from mrd_io import MrdRun, effective_dwell_s, read_mrd
from run_settings import resolve_repository_path
from sequences.rare.rare import RareReconstruction

from .runtime.analysis.residual import residual_qc
from .runtime.contracts import CartesianKSpace, NoiseMeasurements
from .runtime.denoising.snraware import denoise_snraware, load_snraware_result
from .runtime.execution.control import check_cancel
from .runtime.execution.tyger import TygerRuntime
from .runtime.normalization.core import calibrate_noise, reconstruct_snr_fft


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


@dataclass(frozen=True)
class SnrawareQC:
    normalization: NormalizationQC
    denoising: DenoisingQC


@dataclass(frozen=True)
class SnrawareResult:
    """QA-aligned complex image in the original amplitude units, and model-space QC."""

    image: NDArray
    qc: SnrawareQC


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
    fov = np.asarray((fov_mm.x, fov_mm.y, fov_mm.z)) / 1000
    if (encoding.trajectory != mrd.Trajectory.CARTESIAN or size != encoding.recon_space.matrix_size
            or shape != (size.z, size.y, size.x) or not np.all(np.isfinite(fov) & (fov > 0))):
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
    return info.measurement_id, windows, fov, averages, mask


def _matching_noise_and_offset(windows, fov, averages, mask, reconstruction):
    z_count, y_count, x_count = reconstruction.kspace.shape
    nominal_x = (np.arange(x_count) - x_count // 2) / fov[0]
    flags = mrd.AcquisitionFlags
    counts = np.zeros(mask.shape, dtype=int)
    seen = set()
    summed = np.zeros(reconstruction.kspace.shape, dtype=np.complex128)
    noise = []
    dwell = None
    offset = None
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
        deviation = trajectory.astype(float)
        deviation[0] -= nominal_x
        deviation[1] -= (y - y_count // 2) / fov[1]
        deviation[2] -= (z - z_count // 2) / fov[2]
        if offset is None:
            offset = np.median(deviation, axis=1)
        # QA persists nominal trajectories in float32, including large wavevectors.
        tolerance = max(1e-3, float(np.max(np.abs(trajectory))) * 4 * np.finfo(np.float32).eps)
        if np.max(np.abs(deviation - offset[:, None])) > tolerance:
            raise ValueError("SNRAware requires a Cartesian grid with a constant nominal offset.")
        seen.add(row)
        counts[z, y] += 1
        summed[z, y] += window.data[0]

    if not noise:
        raise ValueError("SNRAware requires at least one matching noise window in the acquisition.")
    if (not np.array_equal(counts, averages * mask) or not np.array_equal(counts, reconstruction.repetitions)
            or not np.allclose(summed / np.maximum(counts, 1)[..., None], reconstruction.kspace,
                               rtol=1e-12, atol=1e-12)):
        raise ValueError("The reconstruction does not match the QA MRD sampling and averaged readouts.")
    return np.stack(noise).astype(np.complex128), offset


def _phase_ramp(shape, fov, offset):
    coordinates = np.ogrid[tuple(slice(n) for n in shape)]
    cycles = sum((coord - n // 2) * (extent / n) * dk
                 for coord, n, extent, dk in zip(coordinates, shape, fov[::-1], offset[::-1], strict=True))
    return np.exp(2j * np.pi * cycles)


def centered_fft_reflection_indices(length: int) -> NDArray:
    """Map centered FFT bins to IFFT bins, keeping the even-axis Nyquist bin fixed."""
    return (2 * (length // 2) - np.arange(length)) % length


def _qa_orientation(volume):
    indices = [centered_fft_reflection_indices(length) for length in volume.shape]
    return volume[np.ix_(*indices)]


def _normalization_qc(noise, fit, calibrate, sigma_image, measured_fraction):
    warnings = [noise.metadata["warning"]]
    profile = before = after = normalized = None
    if len(noise.readouts) >= 4:
        try:
            training = calibrate(replace(noise, readouts=noise.readouts[::2]))
        except ValueError:
            warnings.append("The held-out normalization fit could not be estimated from the training windows.")
        else:
            held = fit.readout_images[1::2] / training.sigma
            normalized = held / training.relative_profile
            profile = training.relative_profile
            before = np.sqrt(np.mean(abs(held)**2, axis=0) / 2)
            after = np.sqrt(np.mean(abs(normalized)**2, axis=0) / 2)
    else:
        warnings.append("Fewer than four noise windows. Normalization uses an exploratory profile without a held-out check.")
    if measured_fraction < 1:
        warnings.append("Unmeasured phase lines are zero-filled. The model's noise scaling is exploratory for this sampling mask.")
    return NormalizationQC(
        abs(fit.readout_images), fit.mean_magnitude, np.asarray(fit.fit["expected_mean_magnitude"]),
        fit.relative_profile, profile, before, after, normalized, sigma_image, measured_fraction,
        len(noise.readouts), fit.fit["parameter_at_search_bound"], tuple(warnings),
    )


def _denoising_qc(result, residual_qc):
    pair = result.denoising_pair
    original = pair.input_image.data.astype(np.complex128)
    residual = original - pair.output_image.data
    middle = residual.shape[0] // 2
    metrics = residual_qc(pair).values["full"]
    size = np.linalg.norm(original)
    details = result.provenance["denoising"]
    warnings = (("The model assumes unit component noise. This acquisition uses exploratory SNR calibration.",)
                if details.get("input_warning") else ())
    return DenoisingQC(
        residual[middle].copy(), middle, tuple(metrics["correlation"]["per_slice"]),
        tuple(metrics["moran_i"]["per_slice"]), np.sqrt(np.mean(abs(residual)**2, axis=(1, 2))),
        float(np.linalg.norm(residual) / size) if size else None, warnings,
        details["execution"].get("run_id"), details["worker"].get("seconds"),
    )


def _state_directory(measurement_id, weighting):
    user_data = Path(os.getenv("LOCALAPPDATA") or Path.home() / ".local" / "share")
    state_root = Path(os.getenv("QA_SNRAWARE_STATE_DIR") or user_data / "QA" / "snraware")
    key = sha256(measurement_id.encode()).hexdigest()
    return state_root / key / ("volume" if weighting is None else f"weighting-{weighting:03d}")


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


def _tyger_runtime():
    configured = os.getenv("QA_SNRAWARE_CONFIG")
    try:
        path = resolve_repository_path(configured) if configured else files("snraware").joinpath("tyger_329m.json")
        return TygerRuntime(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError("The supplied Tyger TEP runtime configuration is unavailable or invalid.") from error


def _run_snraware(image, directory, cancel, progress):
    runtime = _tyger_runtime()
    with _exclusive_run(directory):
        if (directory / "validation.json").is_file():
            return load_snraware_result(
                image, runtime=runtime, run_directory=directory, allow_unverified_input=True,
            )
        return denoise_snraware(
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
) -> SnrawareResult:
    """Prepare and process one complete 3D Cartesian volume with matching stored noise.

    Pass the closed MRD and its unmodified QA reconstruction. For ADC and RAPID,
    pass the zero-based acquisition-order weighting and reuse the parsed MRD.
    During ADC Map acquisition, allow_completed_weighting permits a complete
    weighting from a partial MRD snapshot. The selected windows must include
    the full planned weighting with its matching noise and Cartesian data.
    Only the normalized complex64 image is sent to Tyger. The local run state
    can resume or revalidate the same payload. Raw MRD bytes are read-only.
    """
    shape = reconstruction.kspace.shape
    if len(shape) != 3 or min(shape[:2]) < 2 or shape[2] < MIN_READOUT_SAMPLES:
        raise ValueError(f"SNRAware requires a 3D volume with at least {MIN_READOUT_SAMPLES} readout samples.")
    check_cancel(cancel)
    if not isinstance(run, MrdRun):
        run = read_mrd(run)
    measurement_id, windows, fov, averages, mask = _volume_source(
        run, weighting, shape, allow_completed_weighting=allow_completed_weighting,
    )
    noise_readouts, offset = _matching_noise_and_offset(windows, fov, averages, mask, reconstruction)
    noise = NoiseMeasurements(
        readouts=noise_readouts, source_id=measurement_id,
        metadata={
            "origin": "supplied_exploratory", "compatibility_checked": True,
            "preprocessing_confirmation": "Same MRD weighting, readout length, channel, dwell and discard settings.",
            "warning": "Embedded noise flags are available. RF-off and identical analog gain are unverified.",
        },
    )
    if progress is not None:
        progress("SNRAware · fitting the acquisition noise profile")
    fit = calibrate_noise(noise)
    kspace = CartesianKSpace(data=reconstruction.kspace, measured_mask=mask)
    normalized = reconstruct_snr_fft(kspace, fit).non_denoised
    ramp = _phase_ramp(shape, fov, offset)
    average_gain = np.sqrt(averages)
    data = normalized.data * ramp * average_gain
    fraction = float(mask.mean())
    sigma = fit.sigma * np.sqrt(fraction) / average_gain
    normalization = {**normalized.metadata["normalization"], "sigma_image": sigma, "averages": averages}
    image = replace(normalized, data=data, metadata={**normalized.metadata, "normalization": normalization})
    normalization_qc = _normalization_qc(noise, fit, calibrate_noise, sigma, fraction)
    check_cancel(cancel)
    try:
        result = _run_snraware(image, _state_directory(measurement_id, weighting), cancel, progress)
    except OSError as error:
        raise RuntimeError("SNRAware could not access its local run files.") from error
    check_cancel(cancel)
    model_output = result.denoising_pair.output_image.data
    restored = _qa_orientation(model_output * ramp.conj() * fit.relative_profile * sigma)
    return SnrawareResult(restored, SnrawareQC(normalization_qc, _denoising_qc(result, residual_qc)))
