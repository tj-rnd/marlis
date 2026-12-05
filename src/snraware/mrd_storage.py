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
_STAGED_PRODUCT = "qa.snraware.product.v2"
_STAGE = "qa.snraware.stage"
_RAW_RECORD = "qa.snraware.native_raw_image_record"
_STAGE_LABELS = {"raw": "Raw", "q_corrected": "Q-corrected", "snraware": "SNRAware"}
_STAGES = tuple(_STAGE_LABELS)
_UNITS = "qa.snraware.units"
_SOURCE_ID = "qa.snraware.source_measurement_id"
_SOURCE_SHA = "qa.snraware.source_sha256"
_SOURCE_NAME = "qa.snraware.source_filename"
_METHOD = "qa.snraware.processing_method"
_AXES = "qa.snraware.read_ph1_ph2_axes"
_VOLUME_UNITS = "source ADC units"
_ADC_UNITS = "mm2/s"
_RELAXOMETRY_MAP_NAMES = {"t1_map": "T1 map", "t2_map": "T2 map"}
_VOLUME_SERIES = 1
_ADC_SERIES = 2


class _ReadoutGeometry:
    def __init__(self):
        self.counts = {}
        self.dwell_s = {}
        self.contrast_counts = {}

    def add(self, window):
        counters = window.head.idx
        key = None if counters is None else counters.set
        self.counts[key] = self.counts.get(key, 0) + 1
        if window.head.flags & (mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT
                                | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA
                                | mrd.AcquisitionFlags.IS_NAVIGATION_DATA):
            return
        contrast = None if counters is None else counters.contrast
        self.contrast_counts[contrast] = self.contrast_counts.get(contrast, 0) + 1
        dwell = effective_dwell_s(window)
        if self.dwell_s.setdefault(key, dwell) != dwell:
            raise ValueError("SNRAware products require a common effective dwell within each volume.")


@dataclass(frozen=True)
class _Layout:
    measurement_id: str
    sequence_name: str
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

    def image_counters(self, key):
        if type(key) is not int:
            return None, None
        return (None, key) if self.sequence_name == "t2_map" else (key, None)

    def validate_keys(self, keys):
        for key in keys:
            if type(key) is int and 0 <= key < len(self.dwells_s):
                continue
            if type(key) is str and key in self.maps:
                if all(index in keys for index in range(len(self.dwells_s))):
                    continue
                if key in _RELAXOMETRY_MAP_NAMES:
                    raise ValueError("SNRAware relaxometry maps require all source volumes for that stage.")
                raise ValueError("SNRAware ADC maps require all denoised source volumes.")
            raise ValueError(f"Invalid SNRAware image key for this source: {key!r}.")


def _grouped_dwells(expected_counts, status, count, readouts):
    if not expected_counts or any(type(expected) is not int or expected <= 0 for expected in expected_counts):
        raise ValueError("Invalid SNRAware source volume window counts.")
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
        raise ValueError("SNRAware source ADC windows and volume metadata disagree.")
    return tuple(readouts.dwell_s[index] for index in finished)


def _relaxometry_dwells(sequence, series, status, count, readouts, shape):
    times = series["times_s"]
    counts = series["window_counts"]
    if (series["version"] != 1 or len(times) < 3 or len(set(times)) != len(times)
            or not np.all(np.isfinite(times)) or min(times) <= 0):
        raise ValueError("Invalid SNRAware source relaxometry metadata.")
    if sequence == "t1_map":
        if series["time_kind"] != "TI" or len(counts) != len(times):
            raise ValueError("Invalid SNRAware inversion-time metadata.")
        return _grouped_dwells(counts, status, count, readouts)
    mask = np.asarray(series["phase_mask"])
    averages = series["averages"]
    if (series["time_kind"] != "TE" or counts != [count] or readouts.counts != {None: count}
            or mask.shape != shape[:2] or mask.dtype.kind != "b" or not mask.any()
            or type(averages) is not int or averages < 1):
        raise ValueError("Invalid SNRAware echo-series metadata.")
    expected = averages * np.count_nonzero(mask)
    if readouts.contrast_counts != dict.fromkeys(range(len(times)), expected):
        raise ValueError("SNRAware source ADC windows and echo metadata disagree.")
    return (readouts.dwell_s[None],) * len(times)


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
            if series["version"] != 1:
                raise ValueError("Invalid SNRAware source weighting metadata.")
            fov = tuple(series["fov_m"])
            axes, requested = series["axes"], series["requested_dwell_s"]
            counts = [weighting["window_count"] for weighting in series["weightings"]]
            dwells = _grouped_dwells(counts, status, count, readouts)
            if status == "completed":
                maps = tuple(f"adc-{index}" for index in range(1, 13)) if rapid else ("adc",)
        elif info.sequence_name in _RELAXOMETRY_MAP_NAMES:
            series = json.loads(strings["qa.relaxometry.series"])
            fov = tuple(series["fov_m"])
            axes, requested = series["axes"], series["requested_dwell_s"]
            dwells = _relaxometry_dwells(info.sequence_name, series, status, count, readouts, shape)
            if status == "completed":
                maps = (info.sequence_name,)
        else:
            raise ValueError("This sequence cannot supply SNRAware products.")
        if status == "completed" and any(dwell != dwells[0] for dwell in dwells):
            raise ValueError("A complete SNRAware series requires a common effective dwell.")
        if (min(shape) < 2 or not isinstance(axes, str) or sorted(axes) != list("xyz") or len(fov) != 3
                or not np.all(np.isfinite((*fov, requested, *dwells))) or min(*fov, requested, *dwells) <= 0):
            raise ValueError("Invalid SNRAware source image geometry.")
    except (KeyError, TypeError) as error:
        raise ValueError("Missing or invalid SNRAware source image geometry.") from error
    return _Layout(info.measurement_id, info.sequence_name, shape, axes, fov, requested, dwells, maps)


def _product_units(key):
    if type(key) is int:
        return _VOLUME_UNITS
    return "s" if key in _RELAXOMETRY_MAP_NAMES else _ADC_UNITS


def _image_values(layout, key, data):
    values = np.asarray(data)
    is_volume = type(key) is int
    if (values.shape != layout.shape or np.iscomplexobj(values) != is_volume
            or not is_volume and values.dtype.kind != "f"):
        raise ValueError(f"SNRAware product {key!r} has the wrong image shape or type.")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.ascontiguousarray(values[None], dtype=np.complex64 if is_volume else np.float32)


def _image(layout, key, values, index, source, digest, processing_method, *,
           series_index, stage=None, raw_record=None):
    is_volume = type(key) is int
    metadata = {
        _PRODUCT if stage is None else _STAGED_PRODUCT: [
            mrd.ImageMetaValue.Int64(key) if is_volume else mrd.ImageMetaValue.String(key),
        ],
        _UNITS: [mrd.ImageMetaValue.String(_product_units(key))],
        _SOURCE_ID: [mrd.ImageMetaValue.String(layout.measurement_id)],
        _SOURCE_SHA: [mrd.ImageMetaValue.String(digest)],
        _SOURCE_NAME: [mrd.ImageMetaValue.String(source)],
        _AXES: [mrd.ImageMetaValue.String(layout.axes)],
    }
    if stage is not None:
        metadata[_STAGE] = [mrd.ImageMetaValue.String(stage)]
        label = _STAGE_LABELS[stage]
        description = label if is_volume else f"{label} {_RELAXOMETRY_MAP_NAMES.get(key, 'ADC')}"
        metadata["SeriesDescription"] = [mrd.ImageMetaValue.String(description)]
    if raw_record is not None:
        metadata[_RAW_RECORD] = [mrd.ImageMetaValue.Int64(raw_record)]
    if processing_method is not None and stage in (None, "snraware"):
        metadata[_METHOD] = [mrd.ImageMetaValue.String(processing_method)]
    directions = layout.directions()
    source_set, contrast = layout.image_counters(key)
    return mrd.Image(
        head=mrd.ImageHeader(
            image_type=mrd.ImageType.COMPLEX if is_volume else mrd.ImageType.REAL,
            image_index=index, set=source_set, contrast=contrast, image_series_index=series_index,
            field_of_view=layout.field_of_view_mm(key), position=np.zeros(3, dtype=np.float32),
            col_dir=directions[0], line_dir=directions[1], slice_dir=directions[2],
        ),
        data=values, meta=metadata,
    )


def _is_archived(image):
    return _PRODUCT in image.meta or _STAGED_PRODUCT in image.meta


def _series_origin(images):
    previous = max((image.head.image_series_index or 0 for image in images), default=0)
    if previous + 2 * len(_STAGE_LABELS) >= (1 << 32):
        raise ValueError("The MRD has no available series indices for SNRAware products.")
    return previous + 1


def _series_index(origin, stage, key):
    if stage is None:
        return _VOLUME_SERIES if type(key) is int else _ADC_SERIES
    return origin + 2 * _STAGES.index(stage) + int(type(key) is str)


def _matches_geometry(layout, key, image, *, native=False):
    volume = type(key) is int
    expected_set, expected_contrast = layout.image_counters(key)
    matching_set = (image.head.set == expected_set or
                    native and volume and key == 0 and len(layout.dwells_s) == 1 and image.head.set is None)
    return (image.data.shape == (1, *layout.shape)
            and image.data.dtype == np.dtype(np.complex64 if volume else np.float32)
            and image.head.image_type == (mrd.ImageType.COMPLEX if volume else mrd.ImageType.REAL)
            and matching_set and image.head.contrast == expected_contrast
            and np.array_equal(image.head.field_of_view, layout.field_of_view_mm(key))
            and np.array_equal((image.head.col_dir, image.head.line_dir, image.head.slice_dir), layout.directions())
            and (not native or np.array_equal(image.head.position, (0, 0, 0))))


def _native_raw_record(layout, key, values, images):
    # A uniquely identifiable complex source volume can stand in for Raw.
    if type(key) is not int:
        return None
    matches = [
        index for index, image in enumerate(images)
        if _matches_geometry(layout, key, image, native=True) and np.array_equal(image.data, values)
    ]
    return matches[0] if len(matches) == 1 else None


def write_snraware_mrd(path: str | Path, products: Mapping[int | str, NDArray], *,
                      expected_measurement_id: str | None = None,
                      processing_method: str | None = None,
                      raw_products: Mapping[int | str, NDArray] | None = None,
                      q_corrected_products: Mapping[int | str, NDArray] | None = None) -> Path:
    """Atomically add available SNRAware volume and map stages to a closed QA MRD."""
    staged = raw_products is not None or q_corrected_products is not None
    if staged:
        groups = {"raw": raw_products or {}, "q_corrected": q_corrected_products or {}, "snraware": products}
    else:
        groups = {None: products}
    if not any(groups.values()):
        raise ValueError("At least one SNRAware image is required.")
    source = Path(path)
    readouts = _ReadoutGeometry()
    original_images = []

    def check_source_image(image):
        if _is_archived(image):
            raise ValueError("The source MRD already contains SNRAware images.")
        if staged:
            original_images.append(image)

    def build_images(header, status, count, digest):
        layout = _layout(header, status, count, readouts)
        for group in groups.values():
            layout.validate_keys(group)
        origin = _series_origin(original_images) if staged else 0
        references = {}
        index = 0
        for stage, group in groups.items():
            for key, data in group.items():
                values = _image_values(layout, key, data)
                if stage == "raw" and (key in groups["q_corrected"] or key in products):
                    existing = _native_raw_record(layout, key, values, original_images)
                    if existing is not None:
                        references[key] = existing
                        continue
                yield _image(layout, key, values, index, source.name, digest, processing_method,
                             series_index=_series_index(origin, stage, key),
                             stage=stage, raw_record=references.pop(key, None))
                index += 1

    _append_mrd_images_atomically(source, build_images, readouts.add, check_source_image,
                                  expected_measurement_id=expected_measurement_id)
    return source


def _meta(image, name, value_type):
    values = image.meta.get(name, ())
    if len(values) != 1 or not isinstance(values[0], value_type):
        raise ValueError(f"Missing or invalid SNRAware image metadata: {name}.")
    return values[0].value


def _provenance(layout, image):
    digest = _meta(image, _SOURCE_SHA, mrd.ImageMetaValue.String)
    name = _meta(image, _SOURCE_NAME, mrd.ImageMetaValue.String)
    if (_meta(image, _SOURCE_ID, mrd.ImageMetaValue.String) != layout.measurement_id
            or _meta(image, _AXES, mrd.ImageMetaValue.String) != layout.axes
            or not re.fullmatch("[0-9a-f]{64}", digest) or not name):
        raise ValueError("Invalid SNRAware source provenance.")
    return name, digest


def read_snraware_stages(run: MrdRun) -> dict[int | str, dict[str, NDArray]]:
    """Read available stages in QA display order, keyed by source index or derived map."""
    images = [image for image in run.images if _is_archived(image)]
    if not images:
        return {}
    readouts = _ReadoutGeometry()
    for window in run.acquisitions:
        readouts.add(window)
    layout = _layout(run.header, run.status, len(run.acquisitions), readouts)
    first_archive = next(index for index, image in enumerate(run.images) if _is_archived(image))
    original = dict(enumerate(run.images[:first_archive]))
    origin = _series_origin(original.values()) if any(_STAGED_PRODUCT in image.meta for image in images) else 0
    typed_key = (mrd.ImageMetaValue.Int64, mrd.ImageMetaValue.String)
    keyed_images = []
    stage_keys = {stage: set() for stage in _STAGES}
    references = {}
    for image in images:
        if _STAGED_PRODUCT in image.meta:
            stage = _meta(image, _STAGE, mrd.ImageMetaValue.String)
            key = _meta(image, _STAGED_PRODUCT, typed_key)
            if stage not in _STAGE_LABELS or _PRODUCT in image.meta:
                raise ValueError("Invalid stored SNRAware stage.")
        else:
            stage = None
            key = _meta(image, _PRODUCT, typed_key)
        kind = stage or "snraware"
        if key in stage_keys[kind]:
            raise ValueError("Duplicate SNRAware product key.")
        stage_keys[kind].add(key)
        if _RAW_RECORD in image.meta:
            record = _meta(image, _RAW_RECORD, mrd.ImageMetaValue.Int64)
            if stage not in ("q_corrected", "snraware") or type(key) is not int or key in references:
                raise ValueError("Invalid native Raw image reference.")
            references[key] = record
        keyed_images.append((key, stage, kind, image))
    if stage_keys["raw"].intersection(references):
        raise ValueError("Duplicate SNRAware product key within a stage.")
    stage_keys["raw"].update(references)
    for keys in stage_keys.values():
        layout.validate_keys(keys)

    provenance = set()
    result = {}
    for key, stage, kind, image in keyed_images:
        provenance.add(_provenance(layout, image))
        if (not _matches_geometry(layout, key, image)
                or image.head.image_series_index != _series_index(origin, stage, key)
                or _meta(image, _UNITS, mrd.ImageMetaValue.String) != _product_units(key)):
            raise ValueError(f"Invalid stored SNRAware image geometry or units for {key!r}.")
        result.setdefault(key, {})[kind] = image.data[0]
    if len(provenance) != 1:
        raise ValueError("Stored SNRAware products identify different acquisitions.")
    for key, record in references.items():
        image = original.get(record)
        if image is None or not _matches_geometry(layout, key, image, native=True):
            raise ValueError("The native Raw image reference is missing or incompatible.")
        result[key]["raw"] = image.data[0]
    return result


def read_snraware_images(run: MrdRun) -> dict[int | str, NDArray]:
    """Read denoised products from legacy and stage-aware archives."""
    return {key: stages["snraware"] for key, stages in read_snraware_stages(run).items()
            if "snraware" in stages}
