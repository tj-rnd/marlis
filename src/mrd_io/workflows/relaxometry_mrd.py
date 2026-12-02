"""Archive IR-RARE and MESE relaxometry series and maps in one MRD each."""

from collections.abc import Callable, Sequence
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
from sequences.rare.rare import reconstruct_rare
from sequences.relaxometry.mese import MesePlan, fit_t2_map
from sequences.relaxometry.t1_map import fit_t1_map, t1_series_times


_METADATA = "qa.relaxometry.series"
_IMAGE_KIND = "qa.relaxometry.image_kind"
_UNITS = "qa.relaxometry.units"
_TIME_S = "qa.relaxometry.time_s"
_NOISE_SIGMA_MV = "qa.relaxometry.noise_sigma_mv"
_NOISE_METHOD = "qa.relaxometry.noise_method"
_T1 = "t1_map"
_T2 = "t2_map"
ImageCallback = Callable[[int, NDArray[np.complex64], tuple[float, float, float], float], None]
ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class RelaxometryResult:
    sequence_name: str
    images: tuple[NDArray[np.complex64], ...]
    map_s: NDArray[np.float32] | None
    times_s: tuple[float, ...]
    fov_m: tuple[float, float, float]
    axes: str
    status: str
    dwell_s: float | None
    noise_sigma_mv: float | None = None


@dataclass(frozen=True)
class _Geometry:
    matrix: tuple[int, int, int]
    fov_m: tuple[float, float, float]
    axes: str
    requested_dwell_s: float
    averages: int

    @classmethod
    def from_definitions(cls, definitions):
        return cls(
            tuple(map(int, definitions["Matrix"])), tuple(map(float, definitions["FOV"])),
            definitions["Axes"], float(definitions["DwellTime"]), int(definitions["Averages"]),
        )

    def effective_fov(self, dwell_s: float) -> tuple[float, float, float]:
        read, ph1, ph2 = self.fov_m
        return read * self.requested_dwell_s / dwell_s, ph1, ph2


def _header(name, geometry, times_s, window_counts, mask, definitions):
    is_t1 = name == _T1
    nx, ny, nz = geometry.matrix
    x_mm, y_mm, z_mm = (length * 1000 for length in geometry.fov_m)
    space = mrd.EncodingSpaceType(
        matrix_size=mrd.MatrixSizeType(x=nx, y=ny, z=nz),
        field_of_view_mm=mrd.FieldOfViewMm(x=x_mm, y=y_mm, z=z_mm),
    )
    time_limit = mrd.LimitType(maximum=len(times_s) - 1)
    limits = mrd.EncodingLimitsType(
        kspace_encoding_step_0=mrd.LimitType(maximum=nx - 1, center=nx // 2),
        kspace_encoding_step_1=mrd.LimitType(maximum=ny - 1, center=ny // 2),
        kspace_encoding_step_2=mrd.LimitType(maximum=nz - 1, center=nz // 2),
        average=mrd.LimitType(maximum=geometry.averages - 1),
        set=time_limit if is_t1 else None,
        contrast=time_limit if not is_t1 else None,
    )
    metadata = {
        "version": 1,
        "times_s": times_s,
        "time_kind": "TI" if is_t1 else "TE",
        "window_counts": window_counts,
        "fov_m": geometry.fov_m,
        "axes": geometry.axes,
        "averages": geometry.averages,
        "requested_dwell_s": geometry.requested_dwell_s,
        "phase_mask": np.asarray(mask, dtype=bool).tolist(),
        "trajectory": "Nominal Pulseq at requested ADC times, cycles/m, read/ph1/ph2",
        "fit": ("Signed inversion recovery, A - B exp(-TI/T1)" if is_t1
                else "Magnitude monoexponential decay, S0 exp(-TE/T2)"),
    }
    times_ms = [time * 1000 for time in times_s]
    return mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=name,
        ),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[definitions["TR"] * 1000],
            t_i=times_ms if is_t1 else None,
            t_e=times_ms if not is_t1 else None,
            echo_spacing=[definitions["EchoSpacing"] * 1000],
        ),
        encoding=[mrd.EncodingType(
            encoded_space=space, recon_space=space, trajectory=mrd.Trajectory.CARTESIAN,
            encoding_limits=limits, echo_train_length=int(definitions["ETL"]),
        )],
        user_parameters=mrd.UserParametersType(user_parameter_string=[
            mrd.UserParameterStringType(name=_METADATA, value=json.dumps(metadata, allow_nan=False)),
        ]),
    )


def _image_record(name, image, index, fov_m, axes, time_s=None, *, noise_sigma_mv=None):
    is_map = time_s is None
    directions = np.eye(3, dtype=np.float32)[["xyz".index(axis) for axis in axes]]
    meta = {
        _IMAGE_KIND: [mrd.ImageMetaValue.String("map" if is_map else "source")],
        _UNITS: [mrd.ImageMetaValue.String("s" if is_map else "mV")],
    }
    if not is_map:
        meta[_TIME_S] = [mrd.ImageMetaValue.Float64(time_s)]
    elif name == _T2:
        method = "RF-off component MAD, scaled by sqrt(phase_fraction / averages)"
        if noise_sigma_mv is not None:
            meta[_NOISE_SIGMA_MV] = [mrd.ImageMetaValue.Float64(noise_sigma_mv)]
        else:
            method = "Unavailable; fit uses the first-echo relative foreground threshold"
        meta[_NOISE_METHOD] = [mrd.ImageMetaValue.String(method)]
    return mrd.Image(
        head=mrd.ImageHeader(
            image_type=mrd.ImageType.REAL if is_map else mrd.ImageType.COMPLEX,
            image_index=index, image_series_index=index,
            set=index if not is_map and name == _T1 else None,
            contrast=index if not is_map and name == _T2 else None,
            field_of_view=np.array([1000 * length for length in fov_m], dtype=np.float32),
            position=np.zeros(3, dtype=np.float32),
            col_dir=directions[0], line_dir=directions[1], slice_dir=directions[2],
        ),
        data=np.ascontiguousarray(image[None]),
        meta=meta,
    )


def _acquire(controller, writer, path, plan, geometry, offset, total, on_window, *, ti_index=None):
    rows = plan.window_order
    n_readout = geometry.matrix[0]
    points, *_ = plan.sequence.calculate_kspace()
    if points.shape != (3, len(rows) * n_readout):
        raise ValueError("The Pulseq trajectory does not match the relaxometry window plan.")
    axis_order = ["xyz".index(axis) for axis in geometry.axes]
    trajectories = points[axis_order].reshape(3, len(rows), n_readout)

    def receive(window: AdcWindow):
        kind, average, ph2, ph1 = map(int, rows[window.index, :4])
        contrast = int(rows[window.index, 4]) if ti_index is None and kind != 0 else None
        flags = mrd.AcquisitionFlags(0)
        if kind == 0:
            flags = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
        elif kind == 1:
            flags = mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA
        counters = mrd.EncodingCounters(
            set=ti_index, contrast=contrast,
            average=average if kind != 0 else None,
            kspace_encode_step_1=ph1 if kind != 0 else None,
            kspace_encode_step_2=ph2 if kind != 0 else None,
        )
        index = offset + window.index
        writer.append_window(
            index, window.samples[None], dwell_s=window.dwell_s, counters=counters, flags=flags,
            trajectory=trajectories[:, window.index] if kind == 2 else None,
        )
        if on_window is not None:
            on_window(index + 1, total)

    acquired = run_acquisition(controller, plan.sequence, on_window=receive)
    if acquired.outcome.status != "completed" or len(acquired.windows) != len(rows):
        raise RuntimeError(f"{acquired.outcome.detail or 'Relaxometry acquisition failed.'} Partial MRD: {path}")
    dwell_s = acquired.windows[0].dwell_s
    if any(window.dwell_s != dwell_s for window in acquired.windows):
        raise ValueError(f"Every relaxometry window must have the same effective dwell. Partial MRD: {path}")
    return np.stack([window.samples for window in acquired.windows], dtype=np.complex64), dwell_s


def _source_image(samples, rows, geometry, dwell_s, mask):
    result = reconstruct_rare(
        samples, rows, matrix=geometry.matrix, n_averages=geometry.averages,
        fov_m=geometry.fov_m, requested_dwell_s=geometry.requested_dwell_s, dwell_s=dwell_s,
    )
    if not np.array_equal(result.repetitions, np.asarray(mask, dtype=int) * geometry.averages):
        raise ValueError("The received image lines do not match the planned relaxometry sampling.")
    image = result.image.astype(np.complex64)
    image.setflags(write=False)
    return image


def _store_source(writer, name, image, index, time_s, fov_m, axes, dwell_s, on_image):
    writer.append_image(_image_record(name, image, index, fov_m, axes, time_s))
    if on_image is not None:
        writer.flush()
        on_image(index, image, fov_m, dwell_s)


def _finish_map(writer, name, images, map_s, times_s, fov_m, axes, dwell_s, *, noise_sigma_mv=None):
    map_s = np.asarray(map_s, dtype=np.float32)
    writer.append_image(_image_record(name, map_s, len(images), fov_m, axes, noise_sigma_mv=noise_sigma_mv))
    writer.finish("completed")
    return RelaxometryResult(name, tuple(images), map_s, times_s, fov_m, axes, "completed", dwell_s, noise_sigma_mv)


def _estimate_image_noise(samples, plan, averages):
    """Estimate per-component image noise assuming independent k-space samples."""
    noise = samples[plan.window_order[:, 0] == 0]
    if not noise.size:
        return None
    components = np.concatenate((noise.real, noise.imag), axis=0).astype(float)
    deviations = np.abs(components - np.median(components, axis=1, keepdims=True))
    sigma = 1.4826 * np.median(deviations) * np.sqrt(plan.mask.mean() / averages)
    return float(sigma) if np.isfinite(sigma) and sigma > 0 else None


def run_t1_mrd(
    controller: Controller, path: str | Path, *, series: Sequence,
    on_image: ImageCallback | None = None, on_window: ProgressCallback | None = None,
) -> RelaxometryResult:
    """Acquire one RARE volume per TI and store the sources and fitted T1 map."""
    times_s = t1_series_times([item.inversion_time_s for item in series])
    first = series[0].plan
    definitions = first.sequence.definitions
    geometry = _Geometry.from_definitions(definitions)
    fixed_keys = ("EchoSpacing", "TR", "ETL", "InversionSpoilerFlat", "Order")
    for item in series:
        plan = item.plan
        candidate = plan.sequence.definitions
        if (candidate.get("Name") != "rare"
                or candidate.get("InversionTime") != item.inversion_time_s
                or _Geometry.from_definitions(candidate) != geometry
                or any(candidate.get(key) != definitions.get(key) for key in fixed_keys)
                or not np.array_equal(plan.mask, first.mask)
                or not np.array_equal(plan.window_order, first.window_order)):
            raise ValueError("The T1 series must have matching RARE plans that differ only by TI.")
    window_counts = (len(first.window_order),) * len(times_s)
    total = sum(window_counts)
    header = _header(_T1, geometry, times_s, window_counts, first.mask, definitions)

    images = []
    reference_dwell = None
    with MrdWriter(path, header, expected_windows=total) as writer:
        for index, (item, time_s) in enumerate(zip(series, times_s, strict=True)):
            plan = item.plan
            samples, dwell_s = _acquire(
                controller, writer, path, plan, geometry, index * window_counts[0], total, on_window, ti_index=index,
            )
            if reference_dwell is not None and dwell_s != reference_dwell:
                raise ValueError(f"All T1 images must have the same effective dwell. Partial MRD: {path}")
            reference_dwell = dwell_s
            fov_m = geometry.effective_fov(dwell_s)
            image = _source_image(samples, plan.window_order, geometry, dwell_s, plan.mask)
            _store_source(writer, _T1, image, index, time_s, fov_m, geometry.axes, dwell_s, on_image)
            images.append(image)
        return _finish_map(writer, _T1, images, fit_t1_map(images, times_s), times_s,
                           fov_m, geometry.axes, reference_dwell)


def run_t2_mrd(
    controller: Controller, path: str | Path, *, plan: MesePlan,
    on_image: ImageCallback | None = None, on_window: ProgressCallback | None = None,
) -> RelaxometryResult:
    """Acquire one MESE train sequence and store each echo image and fitted T2."""
    times_s = tuple(map(float, plan.echo_times_s))
    definitions = plan.sequence.definitions
    geometry = _Geometry.from_definitions(definitions)
    total = len(plan.window_order)
    header = _header(_T2, geometry, times_s, (total,), plan.mask, definitions)

    images = []
    with MrdWriter(path, header, expected_windows=total) as writer:
        samples, dwell_s = _acquire(controller, writer, path, plan, geometry, 0, total, on_window)
        fov_m = geometry.effective_fov(dwell_s)
        for index, time_s in enumerate(times_s):
            selected = (plan.window_order[:, 0] == 2) & (plan.window_order[:, 4] == index)
            image = _source_image(samples[selected], plan.window_order[selected, :4], geometry, dwell_s, plan.mask)
            _store_source(writer, _T2, image, index, time_s, fov_m, geometry.axes, dwell_s, on_image)
            images.append(image)
        noise_sigma_mv = _estimate_image_noise(samples, plan, geometry.averages)
        map_s = fit_t2_map(images, times_s, noise_sigma=noise_sigma_mv)
        return _finish_map(writer, _T2, images, map_s, times_s,
                           fov_m, geometry.axes, dwell_s, noise_sigma_mv=noise_sigma_mv)


def _image_metadata(image, key):
    values = image.meta.get(key, [])
    return values[0].value if len(values) == 1 else None


def read_relaxometry_mrd(path_or_run: str | Path | MrdRun) -> RelaxometryResult:
    """Read the archived source images and expose the map only for a complete run."""
    run = path_or_run if isinstance(path_or_run, MrdRun) else read_mrd(path_or_run)
    info = run.header.measurement_information
    params = run.header.user_parameters
    name = None if info is None else info.sequence_name
    if name not in (_T1, _T2) or params is None or len(run.header.encoding) != 1:
        raise ValueError("This MRD does not identify a relaxometry run.")
    records = [item.value for item in params.user_parameter_string if item.name == _METADATA]
    if len(records) != 1:
        raise ValueError("The MRD is missing its relaxometry series metadata.")
    metadata = json.loads(records[0])
    size = run.header.encoding[0].encoded_space.matrix_size
    geometry = _Geometry(
        (size.x, size.y, size.z), tuple(metadata["fov_m"]), metadata["axes"],
        metadata["requested_dwell_s"], metadata["averages"],
    )
    times_s = tuple(metadata["times_s"])
    if (metadata.get("version") != 1 or len(times_s) < 3
            or len(geometry.fov_m) != 3 or sorted(geometry.axes) != list("xyz")
            or not np.all(np.isfinite((*times_s, *geometry.fov_m, geometry.requested_dwell_s)))
            or min(*times_s, *geometry.fov_m, geometry.requested_dwell_s) <= 0):
        raise ValueError("Invalid relaxometry time or geometry metadata.")

    first_window = next(
        (adc for adc in run.acquisitions if not adc.head.flags &
         (mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA)),
        None,
    )
    dwell_s = None if first_window is None else effective_dwell_s(first_window)
    fov_m = geometry.fov_m if dwell_s is None else geometry.effective_fov(dwell_s)
    fov_mm = np.array([1000 * length for length in fov_m], dtype=np.float32)
    images = []
    map_s = None
    noise_sigma_mv = None
    original = (image for image in run.images if not is_map_revision(image))
    for index, image in enumerate(original):
        is_map = index == len(times_s)
        if (index > len(times_s) or image.head.image_index != index
                or image.data.shape != (1, size.z, size.y, size.x)
                or not np.array_equal(image.head.field_of_view, fov_mm)):
            raise ValueError("Unexpected archived relaxometry image index or geometry.")
        if is_map:
            if (image.head.image_type != mrd.ImageType.REAL or image.data.dtype != np.float32
                    or _image_metadata(image, _IMAGE_KIND) != "map"
                    or _image_metadata(image, _UNITS) != "s"):
                raise ValueError("Unexpected archived relaxometry map format.")
            map_s = image.data[0]
            noise_sigma_mv = _image_metadata(image, _NOISE_SIGMA_MV)
            if noise_sigma_mv is not None and (not np.isfinite(noise_sigma_mv) or noise_sigma_mv <= 0):
                raise ValueError("Invalid archived T2 image noise estimate.")
        else:
            contrast = image.head.set if name == _T1 else image.head.contrast
            if (contrast != index or image.head.image_type != mrd.ImageType.COMPLEX
                    or image.data.dtype != np.complex64
                    or _image_metadata(image, _IMAGE_KIND) != "source"
                    or _image_metadata(image, _TIME_S) != times_s[index]):
                raise ValueError("Unexpected archived relaxometry source image format.")
            images.append(image.data[0])
    if run.status == "completed" and (len(images) != len(times_s) or map_s is None):
        raise ValueError("The complete MRD is missing source images or the relaxometry map.")
    return RelaxometryResult(name, tuple(images), map_s if run.status == "completed" else None,
                             times_s, fov_m, geometry.axes, run.status, dwell_s, noise_sigma_mv)
