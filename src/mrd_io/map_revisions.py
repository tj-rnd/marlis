"""Append and recover independent quantitative map revisions in a completed MRD."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import re
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import NDArray

from .binary import MrdRun, _append_mrd_images_atomically, effective_dwell_s


_METADATA = "qa.map_revision.v1"
_STAGES = ("raw", "q_corrected", "snraware")
_STAGE_NAMES = ("Raw", "Q-corrected", "SNRAware")
_ENCODINGS = {
    "spds": "qa.spds.v1",
    "spds_afi": "qa.spds_afi.v1",
    "adc_map": "qa.adc.series",
    "rapid": "qa.rapid.series",
    "t1_map": "qa.relaxometry.series",
    "t2_map": "qa.relaxometry.series",
}
_FIELD_MAPS = {"spds", "spds_afi"}
_DIFFUSION_MAPS = {"adc_map", "rapid"}
_EXCLUDED = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA


@dataclass(frozen=True)
class MapProduct:
    key: str
    stage: str
    data: NDArray
    axes: str
    fov_m: tuple[float, float, float]


@dataclass(frozen=True)
class MapRevision:
    revision_id: str
    threshold_label: str
    threshold_value: float
    products: dict[tuple[str, str], NDArray[np.float32]]
    source_sha256: str
    saved_at_utc: str


@dataclass(frozen=True)
class _Layout:
    shape: tuple[int, int, int]
    axes: str
    fov_m: tuple[float, float, float]
    unit: str
    keys: tuple[str, ...]
    stages: tuple[str, ...]

    @property
    def directions(self):
        return np.eye(3, dtype=np.float32)[["xyz".index(axis) for axis in self.axes]]

    @property
    def field_of_view_mm(self):
        return np.asarray([length * 1000 for length in self.fov_m], dtype=np.float32)


def is_map_revision(image: mrd.Image) -> bool:
    """Identify derived map records independently of the original workflow images."""
    return _METADATA in image.meta


def _threshold(label, value):
    if (not isinstance(label, str) or not label.strip()
            or isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < 0):
        raise ValueError("A map revision requires a finite nonnegative threshold and its label.")
    return label, float(value)


def _layout(header: mrd.Header, effective_dwell: float | None) -> _Layout:
    info = header.measurement_information
    params = header.user_parameters
    name = None if info is None else info.sequence_name
    if (name not in _ENCODINGS or params is None or len(header.encoding) != 1
            or header.encoding[0].trajectory != mrd.Trajectory.CARTESIAN):
        raise ValueError("This MRD cannot store a map revision.")
    try:
        verify = next(entry.value for entry in params.user_parameter_string if entry.name == _ENCODINGS[name])
        geometry = json.loads(verify)
        matrix = header.encoding[0].recon_space.matrix_size
        shape = (matrix.z, matrix.y, matrix.x)
        if name in _FIELD_MAPS:
            return _Layout(shape, "xyz", tuple(geometry["fov_m_xyz"]), "T", ("map",), ("raw",))
        if effective_dwell is None:
            raise ValueError("The MRD is missing an image readout for map geometry.")
        readout, ph1, ph2 = geometry["fov_m"]
        fov = (readout * geometry["requested_dwell_s"] / effective_dwell, ph1, ph2)
        if name not in _DIFFUSION_MAPS:
            return _Layout(shape, geometry["axes"], fov, "s", ("map",), ("raw",))
        keys = tuple(f"adc-{index}" for index in range(1, 13)) if name == "rapid" else ("adc",)
        return _Layout(shape, geometry["axes"], fov, "mm2/s", keys, _STAGES)
    except (StopIteration, KeyError, TypeError, ValueError, ArithmeticError) as error:
        raise ValueError("The MRD is missing valid original map geometry.") from error


def _validate_keys(layout, keys):
    if any(key not in layout.keys or stage not in layout.stages for key, stage in keys):
        raise ValueError("Invalid map product or stage for this MRD.")
    for stage in layout.stages:
        products = {key for key, entry_stage in keys if entry_stage == stage}
        if (stage == "raw" or products) and products != set(layout.keys):
            raise ValueError("Every included stage must contain the complete set of maps.")


def _record_data(product, layout):
    data = np.asarray(product.data)
    if (data.dtype.kind != "f" or data.shape != layout.shape or product.axes != layout.axes
            or np.shape(product.fov_m) != (3,)
            or not np.allclose(product.fov_m, layout.fov_m, rtol=1e-6, atol=1e-9)):
        raise ValueError("Map revision geometry does not match the acquired volume.")
    with np.errstate(over="ignore", invalid="ignore"):
        native = np.array(data[None], dtype=np.float32, order="C", copy=True)
    if np.isinf(native).any():
        raise ValueError("A map revision may contain finite values and NaN only.")
    return native


def append_map_revision(
    path: str | Path, *, expected_measurement_id: str, sequence_name: str,
    threshold_label: str, threshold_value: float, products: Iterable[MapProduct],
) -> None:
    """Add a version atomically to the same file and retain all preceding records."""
    if not expected_measurement_id:
        raise ValueError("Saving a map revision requires the original measurement ID.")
    label, threshold = _threshold(threshold_label, threshold_value)
    products = tuple(products)
    keys = {(product.key, product.stage) for product in products}
    if not products or len(keys) != len(products):
        raise ValueError("Map revision products must be nonempty and unique.")
    revision_id = str(uuid4())
    saved_at_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    series_index = 0
    dwell = None

    def inspect_image(image):
        nonlocal series_index
        series_index = max(series_index, image.head.image_series_index or 0)

    def inspect_window(window):
        nonlocal dwell
        if dwell is None and not window.head.flags & _EXCLUDED:
            dwell = effective_dwell_s(window)

    def build_images(header, status, count, source_sha256):
        if status != "completed" or header.measurement_information.sequence_name != sequence_name:
            raise ValueError("Save the map revision to its original completed MRD.")
        layout = _layout(header, dwell)
        _validate_keys(layout, keys)
        directions = layout.directions
        if series_index + 1 >= 1 << 32:
            raise ValueError("The MRD has no available series index for the map revision.")
        for index, product in enumerate(products):
            metadata = {
                "revision_id": revision_id, "measurement_id": expected_measurement_id,
                "sequence_name": sequence_name, "source_sha256": source_sha256,
                "saved_at_utc": saved_at_utc, "threshold_label": label, "threshold_value": threshold,
                "key": product.key, "stage": product.stage, "unit": layout.unit, "axes": layout.axes,
            }
            stage_name = _STAGE_NAMES[_STAGES.index(product.stage)]
            yield mrd.Image(
                head=mrd.ImageHeader(
                    image_type=mrd.ImageType.REAL, image_index=index, image_series_index=series_index + 1,
                    field_of_view=layout.field_of_view_mm, position=np.zeros(3, dtype=np.float32),
                    col_dir=directions[0], line_dir=directions[1], slice_dir=directions[2],
                ),
                data=_record_data(product, layout),
                meta={
                    _METADATA: [mrd.ImageMetaValue.String(json.dumps(metadata, allow_nan=False))],
                    "SeriesDescription": [mrd.ImageMetaValue.String(f"Map revision · {stage_name} · {product.key}")],
                },
            )

    _append_mrd_images_atomically(Path(path), build_images, inspect_window, inspect_image,
                                  expected_measurement_id=expected_measurement_id)


def _record_metadata(image):
    attributes = image.meta[_METADATA]
    if len(attributes) != 1 or not isinstance(attributes[0], mrd.ImageMetaValue.String):
        raise ValueError("Invalid map-revision image metadata.")
    return json.loads(attributes[0].value)


def read_map_revisions(run: MrdRun) -> tuple[MapRevision, ...]:
    """Recover saved versions in insertion order, independent of original processing."""
    images = [image for image in run.images if is_map_revision(image)]
    if not images:
        return ()
    info = run.header.measurement_information
    if run.status != "completed" or info is None or not info.measurement_id:
        raise ValueError("Map revisions require an original completed MRD.")
    first_readout = next((window for window in run.acquisitions if not window.head.flags & _EXCLUDED), None)
    layout = _layout(run.header, None if first_readout is None else effective_dwell_s(first_readout))
    directions = layout.directions
    groups: dict[str, MapRevision] = {}
    last_id = None
    last_series = None
    try:
        for image in images:
            metadata = _record_metadata(image)
            ident = metadata["revision_id"]
            label, threshold = _threshold(metadata["threshold_label"], metadata["threshold_value"])
            sha = metadata["source_sha256"]
            saved_at = metadata["saved_at_utc"]
            key = metadata["key"], metadata["stage"]
            if (not isinstance(ident, str) or not ident or not isinstance(sha, str)
                    or re.fullmatch(r"[a-f0-9]{64}", sha) is None or not isinstance(saved_at, str)
                    or metadata["measurement_id"] != info.measurement_id
                    or metadata["sequence_name"] != info.sequence_name or metadata["unit"] != layout.unit
                    or metadata["axes"] != layout.axes or image.data.dtype != np.float32
                    or image.data.shape != (1, *layout.shape) or image.head.image_type != mrd.ImageType.REAL
                    or not np.array_equal(image.head.field_of_view, layout.field_of_view_mm)
                    or not np.array_equal([image.head.col_dir, image.head.line_dir, image.head.slice_dir], directions)
                    or np.isinf(image.data).any()):
                raise ValueError("A stored map revision does not match its original acquisition.")
            if ident != last_id:
                if ident in groups or image.head.image_series_index == last_series:
                    raise ValueError("Map revision records must be contiguous and in insertion order.")
                groups[ident] = MapRevision(ident, label, threshold, {}, sha, saved_at)
                last_id = ident
                last_series = image.head.image_series_index
            revision = groups[ident]
            if ((label, threshold, sha, saved_at) != (revision.threshold_label, revision.threshold_value,
                                                       revision.source_sha256, revision.saved_at_utc)
                    or image.head.image_series_index != last_series or image.head.image_index != len(revision.products)
                    or key in revision.products):
                raise ValueError("A map revision contains duplicate or inconsistent products.")
            revision.products[key] = image.data[0]
    except (KeyError, TypeError) as error:
        raise ValueError("Invalid map-revision image metadata.") from error
    for revision in groups.values():
        _validate_keys(layout, revision.products)
    return tuple(groups.values())