"""Store and load SNRAware volumes as native MRD v2 image records."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import re

import mrd
import numpy as np
from numpy.typing import NDArray

from mrd_io import MrdRun, effective_dwell_s
from mrd_io.binary import _append_mrd_images_atomically


_PRODUCT = "qa.snraware.product.v1"
_UNITS = "qa.snraware.units"
_SOURCE_ID = "qa.snraware.source_measurement_id"
_SOURCE_SHA = "qa.snraware.source_sha256"
_SOURCE_NAME = "qa.snraware.source_filename"
_AXES = "qa.snraware.read_ph1_ph2_axes"
_VOLUME_UNITS = "source ADC units"
_ADC_UNITS = "mm2/s"
_VOLUME_SERIES = 1
_ADC_SERIES = 2


class _ReadoutGeometry:
    def __init__(self):
        self.counts = {}
        self.dwell_s = {}

    def add(self, window):
        key = None if window.head.idx is None else window.head.idx.set
        self.counts[key] = self.counts.get(key, 0) + 1
        if window.head.flags & (mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA):
            return
        dwell = effective_dwell_s(window)
        if self.dwell_s.setdefault(key, dwell) != dwell:
            raise ValueError("SNRAware products require a common effective dwell within each volume.")


@dataclass(frozen=True)
class _Layout:
    measurement_id: str
    shape: tuple[int, int, int]
    axes: str
    fov_m: tuple[float, float, float]
    requested_dwell_s: float
    dwells_s: tuple[float, ...]
    maps: tuple[str, ...] = ()

    def field_of_view_mm(self, key):
        dwell = self.dwells_s[key if type(key) is int else 0]
        read, ph1, ph2 = self.fov_m
        return np.asarray((read * self.requested_dwell_s / dwell * 1000, ph1 * 1000, ph2 * 1000), dtype=np.float32)

    def directions(self):
        return np.eye(3, dtype=np.float32)[["xyz".index(axis) for axis in self.axes]]

    def validate_keys(self, keys):
        for key in keys:
            if type(key) is int and 0 <= key < len(self.dwells_s):
                continue
            if type(key) is str and key in self.maps:
                if all(index in keys for index in range(len(self.dwells_s))):
                    continue
                raise ValueError("SNRAware ADC maps require all denoised source volumes.")
            raise ValueError(f"Invalid SNRAware image key for this source: {key!r}.")


def _layout(header, status, count, readouts):
    info, params = header.measurement_information, header.user_parameters
    if (info is None or not info.measurement_id or params is None or len(header.encoding) != 1
            or header.encoding[0].trajectory != mrd.Trajectory.CARTESIAN):
        raise ValueError("SNRAware products require a Cartesian QA MRD with a measurement ID.")
    if status not in ("completed", "failed") or (status == "failed" and info.sequence_name != "adc_map"):
        raise ValueError("SNRAware products require a closed supported acquisition.")

    size = header.encoding[0].recon_space.matrix_size
    shape = (size.z, size.y, size.x)
    strings = {item.name: item.value for item in params.user_parameter_string}
    maps = ()
    try:
        if info.sequence_name in ("rare", "dwi"):
            numbers = {item.name: item.value for item in params.user_parameter_double}
            fov = tuple(numbers[f"qa.rare.fov_{axis}_m"] for axis in ("read", "ph1", "ph2"))
            axes = strings["qa.rare.read_ph1_ph2_axes"]
            requested = numbers["qa.rare.requested_dwell_s"]
            if readouts.counts != {None: count}:
                raise ValueError("Unexpected acquisition grouping for a single SNRAware volume.")
            dwells = (readouts.dwell_s[None],)
        elif info.sequence_name in ("adc_map", "rapid"):
            rapid = info.sequence_name == "rapid"
            series = json.loads(strings["qa.rapid.series" if rapid else "qa.adc.series"])
            expected_counts = [weighting["window_count"] for weighting in series["weightings"]]
            if (series["version"] != 1 or not expected_counts
                    or any(type(expected) is not int or expected <= 0 for expected in expected_counts)):
                raise ValueError("Invalid SNRAware source weighting metadata.")
            fov = tuple(series["fov_m"])
            axes, requested = series["axes"], series["requested_dwell_s"]
            observed_counts, finished = {}, []
            remaining = count
            for index, expected in enumerate(expected_counts):
                observed = min(expected, remaining)
                if observed:
                    observed_counts[index] = observed
                if observed == expected:
                    finished.append(index)
                remaining -= observed
            if (remaining or readouts.counts != observed_counts
                    or status == "completed" and len(finished) != len(expected_counts)):
                raise ValueError("SNRAware source ADC windows and weighting metadata disagree.")
            dwells = tuple(readouts.dwell_s[index] for index in finished)
            if status == "completed":
                if any(dwell != dwells[0] for dwell in dwells):
                    raise ValueError("A complete SNRAware series requires a common effective dwell.")
                maps = tuple(f"adc-{index}" for index in range(1, 13)) if rapid else ("adc",)
        else:
            raise ValueError("This sequence cannot supply SNRAware products.")
        if (min(shape) < 2 or not isinstance(axes, str) or sorted(axes) != list("xyz") or len(fov) != 3
                or not np.all(np.isfinite((*fov, requested, *dwells))) or min(*fov, requested, *dwells) <= 0):
            raise ValueError("Invalid SNRAware source image geometry.")
    except (KeyError, TypeError) as error:
        raise ValueError("Missing or invalid SNRAware source image geometry.") from error
    return _Layout(info.measurement_id, shape, axes, fov, requested, dwells, maps)


def _image(layout, key, data, index, source, digest):
    values = np.asarray(data)
    is_volume = type(key) is int
    if (values.shape != layout.shape or np.iscomplexobj(values) != is_volume
            or not is_volume and values.dtype.kind != "f"):
        raise ValueError(f"SNRAware product {key!r} has the wrong image shape or type.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.ascontiguousarray(values[None], dtype=np.complex64 if is_volume else np.float32)
    metadata = {
        _PRODUCT: [mrd.ImageMetaValue.Int64(key) if is_volume else mrd.ImageMetaValue.String(key)],
        _UNITS: [mrd.ImageMetaValue.String(_VOLUME_UNITS if is_volume else _ADC_UNITS)],
        _SOURCE_ID: [mrd.ImageMetaValue.String(layout.measurement_id)],
        _SOURCE_SHA: [mrd.ImageMetaValue.String(digest)],
        _SOURCE_NAME: [mrd.ImageMetaValue.String(source)],
        _AXES: [mrd.ImageMetaValue.String(layout.axes)],
    }
    directions = layout.directions()
    return mrd.Image(
        head=mrd.ImageHeader(
            image_type=mrd.ImageType.COMPLEX if is_volume else mrd.ImageType.REAL,
            image_index=index, set=key if is_volume else None,
            image_series_index=_VOLUME_SERIES if is_volume else _ADC_SERIES,
            field_of_view=layout.field_of_view_mm(key), position=np.zeros(3, dtype=np.float32),
            col_dir=directions[0], line_dir=directions[1], slice_dir=directions[2],
        ),
        data=values, meta=metadata,
    )


def write_snraware_mrd(path: str | Path, products: Mapping[int | str, NDArray], *,
                      expected_measurement_id: str | None = None) -> Path:
    """Atomically add available SNRAware image series to a closed acquisition MRD."""
    if not products:
        raise ValueError("At least one SNRAware image is required.")
    source = Path(path)
    readouts = _ReadoutGeometry()

    def check_source_image(image):
        if _PRODUCT in image.meta:
            raise ValueError("The source MRD already contains SNRAware images.")

    def build_images(header, status, count, digest):
        layout = _layout(header, status, count, readouts)
        layout.validate_keys(products)
        for index, (key, values) in enumerate(products.items()):
            yield _image(layout, key, values, index, source.name, digest)

    _append_mrd_images_atomically(source, build_images, readouts.add, check_source_image,
                                  expected_measurement_id=expected_measurement_id)
    return source


def _meta(image, name, value_type):
    values = image.meta.get(name, ())
    if len(values) != 1 or not isinstance(values[0], value_type):
        raise ValueError(f"Missing or invalid SNRAware image metadata: {name}.")
    return values[0].value


def read_snraware_images(run: MrdRun) -> dict[int | str, NDArray]:
    """Read archived products in QA display order, keyed by source weighting or map."""
    images = [image for image in run.images if _PRODUCT in image.meta]
    if not images:
        return {}
    readouts = _ReadoutGeometry()
    for window in run.acquisitions:
        readouts.add(window)
    layout = _layout(run.header, run.status, len(run.acquisitions), readouts)
    keys = [_meta(image, _PRODUCT, (mrd.ImageMetaValue.Int64, mrd.ImageMetaValue.String)) for image in images]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate SNRAware product key.")
    layout.validate_keys(set(keys))
    provenance = set()
    result = {}
    directions = layout.directions()
    for key, image in zip(keys, images, strict=True):
        volume = type(key) is int
        digest = _meta(image, _SOURCE_SHA, mrd.ImageMetaValue.String)
        name = _meta(image, _SOURCE_NAME, mrd.ImageMetaValue.String)
        provenance.add((name, digest))
        if (_meta(image, _SOURCE_ID, mrd.ImageMetaValue.String) != layout.measurement_id
                or _meta(image, _AXES, mrd.ImageMetaValue.String) != layout.axes
                or not re.fullmatch("[0-9a-f]{64}", digest) or not name):
            raise ValueError("Invalid SNRAware source provenance.")
        if (image.data.shape != (1, *layout.shape)
                or image.data.dtype != np.dtype(np.complex64 if volume else np.float32)
                or image.head.image_type != (mrd.ImageType.COMPLEX if volume else mrd.ImageType.REAL)
                or image.head.set != (key if volume else None)
                or image.head.image_series_index != (_VOLUME_SERIES if volume else _ADC_SERIES)
                or _meta(image, _UNITS, mrd.ImageMetaValue.String) != (_VOLUME_UNITS if volume else _ADC_UNITS)
                or not np.array_equal(image.head.field_of_view, layout.field_of_view_mm(key))
                or not np.array_equal((image.head.col_dir, image.head.line_dir, image.head.slice_dir), directions)):
            raise ValueError(f"Invalid stored SNRAware image geometry or units for {key!r}.")
        result[key] = image.data[0]
    if len(provenance) != 1:
        raise ValueError("Stored SNRAware products identify different acquisitions.")
    return result
