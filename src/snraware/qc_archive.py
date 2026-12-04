"""Save optional SNRAware QC in the acquisition directory's qc_snraware subfolder."""

from collections.abc import Mapping
import json
from math import isfinite
from numbers import Real
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .processing import DenoisingQC, NormalizationQC, SnrawareQC


QcReports = dict[int | str, tuple[tuple[str, SnrawareQC], ...]]
_LEGACY_SCHEMA_VERSION = 1
_SCHEMA_VERSION = 2
_NORMALIZATION_ARRAYS = (
    "readout_magnitude", "mean_magnitude", "fitted_mean_magnitude", "relative_profile",
)
_HOLDOUT_ARRAYS = (
    "holdout_profile", "holdout_rms_before", "holdout_rms_after", "holdout_normalized",
)
_NORMALIZATION_VALUES = ("sigma_image", "measured_fraction", "noise_count", "fit_at_bound", "warnings")
_DENOISING_ARRAYS = ("residual_middle", "rms")
_DENOISING_VALUES = (
    "slice_index", "correlation", "moran_i", "relative_l2", "warnings", "run_id", "inference_seconds",
)
_REDEEM_NORMALIZATION_FIELD = "redeem_background"
_BACKGROUND_ROI_ARRAY = "background_roi_magnitude"
_REDEEM_DENOISING_FIELD = "redeem_measures"


def _qc_path(source: Path) -> Path:
    return source.parent / "qc_snraware" / f"{source.stem}_snraware_qc.npz"


def _number(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _numeric_array(value, dimensions: int, kinds: str) -> bool:
    return (isinstance(value, np.ndarray) and value.ndim == dimensions and value.size > 0
            and value.dtype.kind in kinds and np.all(np.isfinite(value)))


def _validate_redeem_background(background: dict) -> None:
    histograms = background.get("histograms") if isinstance(background, dict) else None
    if not isinstance(histograms, dict):
        raise ValueError("Invalid REDEEM normalization QC background.")
    for name in ("real", "imaginary", "magnitude"):
        histogram = histograms.get(name)
        if not isinstance(histogram, dict):
            raise ValueError("Invalid REDEEM normalization QC histogram.")
        counts, edges = histogram.get("counts"), histogram.get("edges")
        if (not isinstance(counts, list) or not counts
                or any(not _integer(value) or value < 0 for value in counts)
                or not isinstance(edges, list) or len(edges) != len(counts) + 1
                or any(not _number(value) for value in edges)
                or any(left >= right for left, right in zip(edges, edges[1:]))
                or not _number(histogram.get("mean")) or not _number(histogram.get("sd"))):
            raise ValueError("Invalid REDEEM normalization QC histogram values.")
        expected = histogram.get("expected_unit_noise_counts")
        if ("expected_unit_noise_counts" not in histogram or expected is not None
                and (not isinstance(expected, list) or len(expected) != len(counts)
                     or any(not _number(value) or value < 0 for value in expected))):
            raise ValueError("Invalid REDEEM normalization QC histogram reference.")


def _validate_background_roi_reference(reference, background, shape, depth):
    if (not _numeric_array(reference, 2, "f") or reference.dtype != np.dtype(np.float32)
            or reference.shape != shape or np.any(reference < 0)):
        raise ValueError("Invalid SNRAware QC background ROI magnitude.")
    roi = background.get("roi") if isinstance(background, dict) else None
    if not isinstance(roi, dict):
        raise ValueError("SNRAware QC background magnitude requires a matching ROI.")
    index, bounds = roi.get("slice_index"), roi.get("xyxy")
    if (not _integer(index) or not 0 <= index < depth or not isinstance(bounds, list)
            or len(bounds) != 4 or any(not _integer(value) for value in bounds)):
        raise ValueError("Invalid SNRAware QC background ROI bounds.")
    x0, y0, x1, y1 = bounds
    height, width = shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Invalid SNRAware QC background ROI bounds.")


def _validate_redeem_measures(measures: dict, depth: int) -> None:
    if (not isinstance(measures, dict) or not isinstance(measures.get("full"), dict)
            or "acquired_support" not in measures or not isinstance(measures.get("definition"), str)):
        raise ValueError("Invalid REDEEM denoising QC measures.")
    for scope in (measures["full"], measures["acquired_support"]):
        if scope is None:
            continue
        if not isinstance(scope, dict):
            raise ValueError("Invalid REDEEM denoising QC scope.")
        for name in ("correlation", "real_correlation", "imaginary_correlation", "moran_i"):
            row = scope.get(name)
            if not isinstance(row, dict):
                raise ValueError("Invalid REDEEM denoising QC metric.")
            values = row.get("per_slice")
            if (not isinstance(values, list) or len(values) != depth
                    or any(value is not None and not _number(value) for value in values)
                    or not _integer(row.get("valid_slices"))
                    or row["valid_slices"] != sum(value is not None for value in values)
                    or not _integer(row.get("total_slices")) or row["total_slices"] != depth
                    or any(key not in row or row[key] is not None and not _number(row[key])
                           for key in ("mean", "sd"))):
                raise ValueError("Invalid REDEEM denoising QC metric values.")


def _validate_report(report: SnrawareQC) -> None:
    norm, denoise = report.normalization, report.denoising
    magnitude = norm.readout_magnitude
    if not _numeric_array(magnitude, 2, "fiu"):
        raise ValueError("Invalid SNRAware QC noise readouts.")
    noise_count, readout = magnitude.shape
    if (not _integer(norm.noise_count) or norm.noise_count != noise_count
            or not _number(norm.sigma_image) or norm.sigma_image <= 0
            or not _number(norm.measured_fraction) or not 0 < norm.measured_fraction <= 1
            or not isinstance(norm.fit_at_bound, (bool, np.bool_))):
        raise ValueError("Invalid SNRAware QC normalization metadata.")

    profiles = (norm.mean_magnitude, norm.fitted_mean_magnitude, norm.relative_profile)
    holdout = norm.holdout_normalized
    held_profiles = (norm.holdout_profile, norm.holdout_rms_before, norm.holdout_rms_after)
    if holdout is not None:
        if not _numeric_array(holdout, 2, "c") or holdout.shape[1] != readout:
            raise ValueError("Invalid SNRAware QC held-out noise.")
        profiles += held_profiles
    elif any(value is not None for value in held_profiles):
        raise ValueError("Incomplete SNRAware QC held-out noise.")
    if any(not _numeric_array(curve, 1, "fiu") or curve.size != readout for curve in profiles):
        raise ValueError("Invalid SNRAware QC readout profiles.")

    residual = denoise.residual_middle
    rms = denoise.rms
    if (not _numeric_array(residual, 2, "c") or residual.shape[1] != readout
            or not _numeric_array(rms, 1, "fiu") or not _integer(denoise.slice_index)
            or not 0 <= denoise.slice_index < rms.size):
        raise ValueError("Invalid SNRAware QC residual geometry.")
    for metric in (denoise.correlation, denoise.moran_i):
        if (not isinstance(metric, tuple) or len(metric) != rms.size
                or any(value is not None and not _number(value) for value in metric)):
            raise ValueError("Invalid SNRAware QC slice metrics.")
    for value in (denoise.relative_l2, denoise.inference_seconds):
        if value is not None and (not _number(value) or value < 0):
            raise ValueError("Invalid SNRAware QC denoising metadata.")
    if denoise.run_id is not None and not isinstance(denoise.run_id, str):
        raise ValueError("Invalid SNRAware QC run ID.")
    if denoise.redeem_measures is not None:
        if holdout is not None:
            raise ValueError("REDEEM normalization QC does not contain held-out noise.")
        _validate_redeem_measures(denoise.redeem_measures, rms.size)
    if norm.redeem_background is not None:
        if denoise.redeem_measures is None:
            raise ValueError("REDEEM normalization QC requires the matching denoising QC.")
        _validate_redeem_background(norm.redeem_background)
    if norm.background_roi_magnitude is not None:
        _validate_background_roi_reference(
            norm.background_roi_magnitude, norm.redeem_background, residual.shape, rms.size,
        )
    for warnings in (norm.warnings, denoise.warnings):
        if not isinstance(warnings, tuple) or any(not isinstance(warning, str) for warning in warnings):
            raise ValueError("Invalid SNRAware QC warnings.")


def _valid_product(key: int | str) -> bool:
    if type(key) is int:
        return key >= 0
    return isinstance(key, str) and (key in ("adc", "t1_map", "t2_map")
                                     or re.fullmatch(r"adc-(?:[1-9]|1[0-2])", key) is not None)


def _json_numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError("SNRAware QC metadata must contain JSON-compatible scalars.")


def _save_record(arrays, prefix: str, item, array_fields, value_fields, optional_field: str) -> dict:
    for name in array_fields:
        value = getattr(item, name)
        if value is not None:
            arrays[f"{prefix}_{name}"] = value
    record = {name: getattr(item, name) for name in value_fields}
    optional = getattr(item, optional_field)
    if optional is not None:
        record[optional_field] = optional
    return record


def write_snraware_qc(
    source: Path, measurement_id: str, reports: Mapping[int | str, tuple[tuple[str, SnrawareQC], ...]],
) -> Path:
    """Publish an acquisition-bound QC sidecar through a same-directory temporary file."""
    if not isinstance(measurement_id, str) or not measurement_id or not reports:
        raise ValueError("SNRAware QC requires a measurement ID and at least one report.")
    products = []
    records = []
    arrays = {}
    identity_indices = {}
    for key, entries in reports.items():
        if not _valid_product(key) or not entries:
            raise ValueError("Invalid SNRAware QC product.")
        references = []
        for label, report in entries:
            if not isinstance(label, str) or not label or not isinstance(report, SnrawareQC):
                raise ValueError("Invalid SNRAware QC report.")
            identity = id(report)
            if identity not in identity_indices:
                _validate_report(report)
                index = len(records)
                identity_indices[identity] = index
                records.append({
                    "normalization": _save_record(
                        arrays, f"{index}_norm", report.normalization,
                        _NORMALIZATION_ARRAYS + _HOLDOUT_ARRAYS + (_BACKGROUND_ROI_ARRAY,), _NORMALIZATION_VALUES,
                        _REDEEM_NORMALIZATION_FIELD,
                    ),
                    "denoising": _save_record(
                        arrays, f"{index}_denoise", report.denoising, _DENOISING_ARRAYS, _DENOISING_VALUES,
                        _REDEEM_DENOISING_FIELD,
                    ),
                })
            references.append((label, identity_indices[identity]))
        products.append((key, references))
    version = _LEGACY_SCHEMA_VERSION
    if any(_REDEEM_DENOISING_FIELD in record["denoising"] for record in records):
        version = _SCHEMA_VERSION
    manifest = json.dumps(
        {"version": version, "measurement_id": measurement_id, "records": records, "products": products},
        allow_nan=False, default=_json_numpy_scalar,
    )
    destination = _qc_path(source)
    destination.parent.mkdir(exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=destination.parent, suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            encoded = np.frombuffer(manifest.encode("utf-8"), dtype=np.uint8)
            np.savez_compressed(output, allow_pickle=False, manifest=encoded, **arrays)
            output.flush()
            os.fsync(output.fileno())
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _load_record(arrays, records, index: int, version: int) -> SnrawareQC:
    metadata = records[index]
    norm = metadata["normalization"]
    denoise = metadata["denoising"]
    for values, fields, optional in (
        (norm, _NORMALIZATION_VALUES, _REDEEM_NORMALIZATION_FIELD),
        (denoise, _DENOISING_VALUES, _REDEEM_DENOISING_FIELD),
    ):
        required = set(fields)
        allowed = required | {optional} if version == _SCHEMA_VERSION else required
        if not isinstance(values, dict) or not required <= values.keys() <= allowed:
            raise ValueError("Invalid SNRAware QC record metadata.")
    for group, names in ((norm, ("warnings",)), (denoise, ("warnings", "correlation", "moran_i"))):
        for name in names:
            if not isinstance(group[name], list):
                raise ValueError("Invalid SNRAware QC record values.")
            group[name] = tuple(group[name])
    reference = arrays.get(f"{index}_norm_{_BACKGROUND_ROI_ARRAY}")
    if reference is not None and version != _SCHEMA_VERSION:
        raise ValueError("SNRAware QC background ROI magnitude requires archive version 2.")
    normalization = NormalizationQC(
        background_roi_magnitude=reference,
        **norm,
        **{name: arrays[f"{index}_norm_{name}"] for name in _NORMALIZATION_ARRAYS},
        **{name: arrays.get(f"{index}_norm_{name}") for name in _HOLDOUT_ARRAYS},
    )
    denoising = DenoisingQC(
        **denoise, **{name: arrays[f"{index}_denoise_{name}"] for name in _DENOISING_ARRAYS},
    )
    report = SnrawareQC(normalization, denoising)
    _validate_report(report)
    return report


def read_snraware_qc(source: Path, measurement_id: str) -> QcReports:
    """Load an optional QC sidecar for this measurement without pickled arrays."""
    canonical = _qc_path(source)
    legacy = source.parent / "qc" / canonical.name
    for path in (canonical, legacy):
        try:
            input_file = path.open("rb")
        except FileNotFoundError:
            continue
        break
    else:
        return {}

    try:
        with input_file, np.load(input_file, allow_pickle=False) as arrays:
            encoded = arrays["manifest"]
            if encoded.dtype != np.uint8 or encoded.ndim != 1:
                raise ValueError("Invalid SNRAware QC manifest.")
            manifest = json.loads(encoded.tobytes().decode("utf-8"))
            version = manifest.get("version")
            if type(version) is not int or version not in (_LEGACY_SCHEMA_VERSION, _SCHEMA_VERSION):
                raise ValueError("Unsupported SNRAware QC version.")
            if not isinstance(measurement_id, str) or not measurement_id or manifest["measurement_id"] != measurement_id:
                raise ValueError("SNRAware QC belongs to a different acquisition.")
            records, products = manifest["records"], manifest["products"]
            if not isinstance(records, list) or not isinstance(products, list) or not records or not products:
                raise ValueError("Invalid SNRAware QC manifest.")
            loaded = {}
            reports = {}
            for key, entries in products:
                if not _valid_product(key) or key in reports or not isinstance(entries, list) or not entries:
                    raise ValueError("Invalid or repeated SNRAware QC product.")
                references = []
                for label, index in entries:
                    if (not isinstance(label, str) or not label
                            or type(index) is not int or not 0 <= index < len(records)):
                        raise ValueError("Invalid SNRAware QC report reference.")
                    if index not in loaded:
                        loaded[index] = _load_record(arrays, records, index, version)
                    references.append((label, loaded[index]))
                reports[key] = tuple(references)
            if len(loaded) != len(records):
                raise ValueError("Unreferenced SNRAware QC records.")
            return reports
    except (AttributeError, BadZipFile, EOFError, KeyError, OverflowError, TypeError) as error:
        raise ValueError("Invalid SNRAware QC archive.") from error
