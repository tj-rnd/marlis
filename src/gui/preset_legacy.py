"""Recover operator inputs explicitly recorded by older QA MRD writers."""

from __future__ import annotations

import json
import re
from math import isclose, isfinite
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mrd

    from .workflows import Parameter, Workflow


_PULSEQ_PLAN = "qa.pulseq_file.v1"
_CARTESIAN_ORDER = {"in-out", "out-in", "linear", "in-out-ph1", "linear-ph1"}


def _sequence_name(header: mrd.Header) -> str:
    name = getattr(header.measurement_information, "sequence_name", None)
    return name.strip().casefold() if isinstance(name, str) else ""


def _parameters(header: mrd.Header) -> dict:
    values = {}
    duplicates = set()
    metadata = header.user_parameters
    if metadata is not None:
        for field in ("user_parameter_long", "user_parameter_double", "user_parameter_string",
                      "user_parameter_base64"):
            for record in getattr(metadata, field, ()):
                if record.name in values:
                    duplicates.add(record.name)
                values[record.name] = record.value
    return {name: value for name, value in values.items() if name not in duplicates}


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate MRD metadata key.")
    return result


def _object(metadata: dict, key: str, *, versioned: bool = False) -> dict:
    value = metadata.get(key)
    if not isinstance(value, str):
        return {}
    try:
        data = json.loads(value, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or (versioned and (type(data.get("version")) is not int or data["version"] != 1)):
        return {}
    return data


def external_pulseq_identity(header: mrd.Header) -> tuple[str, str]:
    """Return the original sequence basename and content hash, never a host path."""
    if _sequence_name(header) not in ("pulseq_file", "external_pulseq_file"):
        raise ValueError("This MRD is not a QA Pulseq file acquisition.")
    plan = _object(_parameters(header), _PULSEQ_PLAN)
    name, digest = plan.get("source_name"), plan.get("source_sha256")
    if (not isinstance(name, str) or name != name.strip() or PureWindowsPath(name).name != name
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or PureWindowsPath(name).suffix.casefold() != ".seq"
            or not isinstance(digest, str) or re.fullmatch(r"[a-fA-F0-9]{64}", digest) is None):
        raise ValueError("This MRD does not record a valid Pulseq source filename and SHA-256.")
    return name, digest.casefold()


def _select(metadata: dict, prefix: str = "", **fields) -> dict:
    return {target: metadata.get(prefix + source) for target, source in fields.items()}


def _number(value) -> bool:
    return type(value) is int or (type(value) is float and isfinite(value))


def _positive_triple(value) -> tuple | None:
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(item) and item > 0 for item in value):
        return tuple(value)
    return None


def _time_s(header: mrd.Header, field: str) -> float | None:
    values = getattr(header.sequence_parameters, field, ())
    return values[0] / 1000 if len(values) == 1 and _number(values[0]) else None


def _one_window_scans(metadata: dict) -> int | None:
    """The listed single-window builders never acquire an ADC window in dummy scans."""
    count = metadata.get("qa.expected_adc_windows")
    return count if metadata.get("qa.schema_version") == 1 and type(count) is int and 0 < count < 2**32 else None


def _cartesian_inputs(header: mrd.Header) -> dict:
    inputs = {"tr": _time_s(header, "t_r")}
    if len(header.encoding) != 1:
        return inputs
    encoding = header.encoding[0]
    matrix = encoding.encoded_space.matrix_size
    return dict(inputs, n_readout=matrix.x, n_ph1=matrix.y, n_ph2=matrix.z, etl=encoding.echo_train_length)


def _cartesian_axes(value) -> str | None:
    return value if isinstance(value, str) and sorted(value) == ["x", "y", "z"] else None


def _series_amplitudes(rows, *, rapid: bool) -> tuple | None:
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return None
    groups = {}
    for row in rows:
        direction = row.get("direction_id") if rapid else 1
        amplitude = row.get("amplitude_mt_per_m")
        if (type(direction) is not int or direction < 0 or not _number(amplitude) or amplitude < 0):
            return None
        groups.setdefault(direction, []).append(amplitude)
    if rapid:
        if groups.pop(0, None) != [0, 0] or set(groups) != set(range(1, 13)):
            return None
    amplitudes = groups.get(1, [])
    if (len(amplitudes) < (3 if rapid else 2) or len(set(amplitudes)) != len(amplitudes)
            or (rapid and (min(amplitudes) <= 0 or any(values != amplitudes for values in groups.values())))):
        return None
    return tuple(amplitudes)


def _sweep_amplitudes(metadata: dict, prefix: str) -> dict:
    points = [value for key, value in metadata.items() if key.startswith(prefix)]
    length = len(points)
    if length < 2:
        return {}
    points = [metadata.get(f"{prefix}{index}") for index in range(length)]
    if not all(_number(value) and 0 < value <= 100 for value in points):
        return {}
    step = (points[-1] - points[0]) / (length - 1)
    if step <= 0 or not all(isclose(value, points[0] + step * index, abs_tol=1e-12)
                            for index, value in enumerate(points)):
        return {}
    return {"start_percent": points[0], "end_percent": points[-1], "n_amplitudes": length}


def _legacy_inputs(header: mrd.Header, workflow_id: str, meta: dict) -> dict:
    if workflow_id in ("rare", "dwi"):
        prefix = "qa.rare."
        dwell = meta.get(prefix + "requested_dwell_s")
        axes = _cartesian_axes(meta.get(prefix + "read_ph1_ph2_axes"))
        order = meta.get(prefix + "sampling_order")
        fov = _positive_triple(tuple(meta.get(prefix + f"fov_{axis}_m") for axis in ("read", "ph1", "ph2")))
        inputs = dict(_cartesian_inputs(header), fov=fov, dwell=dwell, axes=axes,
                      order=order if isinstance(order, str) and order in _CARTESIAN_ORDER else None,
                      n_averages=meta.get(prefix + "averages"))
        if workflow_id == "dwi":
            encoding = _object(meta, "qa.dwi.encoding", versioned=True)
            for field, key, allow_zero in (
                ("diff_grad_amplitude", "amplitude_mt_per_m", True), ("diff_flat_time", "flat_s", True),
                ("diff_ramp_time", "ramp_s", False), ("diff_delta", "separation_s", False),
                ("prep_te", "preparation_te_s", False),
            ):
                value = encoding.get(key)
                if _number(value) and (value > 0 or (allow_zero and value == 0)):
                    inputs[field] = value
        return inputs
    if workflow_id in ("adc_map", "rapid"):
        rapid = workflow_id == "rapid"
        plan = _object(meta, "qa.rapid.series" if rapid else "qa.adc.series", versioned=True)
        return dict(_cartesian_inputs(header), fov=_positive_triple(plan.get("fov_m")),
                    axes=_cartesian_axes(plan.get("axes")), n_averages=plan.get("averages"),
                    dwell=plan.get("requested_dwell_s"),
                    amplitudes_mtm=_series_amplitudes(plan.get("weightings"), rapid=rapid))
    if workflow_id in ("rare_echo_train", "dwi_echo_train"):
        return dict(_select(_object(meta, "qa.echo_train.v1"), etl="echoes", n_repetitions="repetitions",
                            n_dummies="dummies", n_readout="readout_samples", center_samples="center_samples",
                            dwell="requested_dwell_s"), tr=_time_s(header, "t_r"))
    if workflow_id == "spds":
        plan = _object(meta, "qa.spds.v1")
        threshold = plan.get("threshold_fraction")
        return dict(_select(plan, dwell="requested_dwell_s", n_scans="scans_per_contrast"),
                    threshold_fraction=threshold if _number(threshold) and 0 <= threshold < 1 else None,
                    tr=_time_s(header, "t_r"),
                    fov_m=_positive_triple(plan.get("fov_m_xyz")),
                    **dict(zip(("n_x", "n_y", "n_z"), _positive_triple(plan.get("matrix_xyz")) or ())))
    if workflow_id == "spds_afi":
        plan = _object(meta, "qa.spds_afi.v1")
        tr_s = plan.get("tr_s")
        tr_1, tr_2 = (tr_s if isinstance(tr_s, (list, tuple)) and len(tr_s) == 2
                      and all(_number(tr) for tr in tr_s) and 0 < tr_s[0] < tr_s[1] else (None, None))
        threshold = plan.get("threshold_fraction")
        return dict(_select(plan, dwell="requested_dwell_s", n_scans="scans_per_contrast",
                            delay_s="delay_s", rf_duration="rf_duration_s", flip_deg="nominal_flip_deg",
                            freq_offset="frequency_offset_hz", n_dummies="n_dummies",
                            grad_ramp_time="grad_ramp_time_s", plateau_guard_s="plateau_guard_s",
                            spoiler_cycles="spoiler_cycles", spoiler_duration_s="spoiler_duration_s"),
                    tr_1=tr_1, tr_2=tr_2, fov_m=_positive_triple(plan.get("fov_m_xyz")),
                    threshold_fraction=threshold if _number(threshold) and 0 <= threshold < 1 else None,
                    **dict(zip(("n_x", "n_y", "n_z"), _positive_triple(plan.get("matrix_xyz")) or ())))
    if workflow_id == "spgr":
        plan = _object(meta, "qa.spgr.v1")
        fields = ("fov", "dwell", "te_1", "te_2", "tr_1", "tr_2_factor", "flip_angle_deg", "rf_duration",
                  "spoiler_cycles", "n_dummies", "n_readout",
                  "n_repetitions", "discard_repetitions", "snr_threshold")
        return {key: plan.get(key) for key in fields} | {"spoiler_extent": _positive_triple(plan.get("spoiler_extent"))}
    if workflow_id in ("find_larmor", "spin_echo_find_larmor") and meta.get("qa.find_larmor.version") == 1:
        return _select(meta, "qa.find_larmor.", n_acquisitions="iterations", n_scans="scans_per_iteration")
    if workflow_id in ("shimming", "spin_echo_shimming") and meta.get("qa.shimming.version") == 1:
        return _select(meta, "qa.shimming.", n_scans="scans_per_trial", n_readout="samples_per_window",
                       dwell="requested_dwell_s", peak_width_hz="peak_width_hz")
    if workflow_id == "spin_echo_1d":
        axis = meta.get("qa.spin_echo_1d.axis")
        return dict(_select(meta, "qa.spin_echo_1d.", fov="fov_m", dwell="requested_dwell_s"),
                    axis=axis if isinstance(axis, str) and axis in ("x", "y", "z") else None,
                    tr=_time_s(header, "t_r"), te=_time_s(header, "t_e"), n_scans=_one_window_scans(meta))
    if workflow_id == "gradient_efficiency":
        prefix = "qa.spin_echo_1d."
        lengths = tuple(meta.get(prefix + f"known_length_{axis}_m") for axis in "xyz")
        axes = meta.get(prefix + "axes")
        axes = tuple(axis.strip().lower() for axis in axes.split(",")) if isinstance(axes, str) else ()
        iterations = meta.get(prefix + "n_iterations")
        return dict(_select(meta, prefix, fov_m="fov_m", dwell="requested_dwell_s",
                            threshold_fraction="threshold_fraction", noise_sigma="noise_sigma"),
                    known_length_m=(_positive_triple(lengths) if any(value is not None for value in lengths)
                                    else meta.get(prefix + "known_length_m")),
                    axes=(", ".join(axes) if all(axis in ("x", "y", "z") for axis in axes)
                          and len(set(axes)) == len(axes) else None),
                    n_iterations=int(iterations) if isinstance(iterations, str)
                    and re.fullmatch(r"[0-9]{1,10}", iterations) else None)
    if workflow_id == "rabiflops" and meta.get("qa.rabiflops.analysis_version") == 1:
        prefix = "qa.rabiflops."
        return dict(_select(meta, prefix, rf_duration="rf_duration_s", tr="tr_s", acq_delay="rf_to_adc_delay_s",
                            dwell="requested_dwell_s", phase_width_hz="phase_width_hz", freq_offset="frequency_offset_hz",
                            integration_width_hz="integration_width_hz",
                            n_scans="scans_per_amplitude", n_readout="samples_per_window",
                            n_dummies="dummies_per_amplitude", exclude_last="exclude_last"),
                    **_sweep_amplitudes(meta, prefix + "amplitude_percent."))
    if workflow_id == "spin_echo_rabiflops" and meta.get("qa.spin_echo_rabiflops.version") == 1:
        prefix = "qa.spin_echo_rabiflops."
        return dict(_select(meta, prefix, rf_duration="duration_s", refocusing_ratio="refocusing_ratio",
                            n_scans="scans", n_readout="samples"), tr=_time_s(header, "t_r"), te=_time_s(header, "t_e"),
                    **_sweep_amplitudes(meta, prefix + "excitation_percent."))
    if workflow_id in ("noise", "noise_profile"):
        return dict(_select(meta, "qa.noise.", lna_gain_db="lna_gain_db", fit_order="fit_order"),
                    tr=_time_s(header, "t_r"), n_scans=_one_window_scans(meta))
    if workflow_id in ("fid", "fid_raw", "spin_echo", "spin_echo_raw"):
        return {"n_scans": _one_window_scans(meta)}
    if workflow_id == "external_pulseq_file":
        return {"n_scans": _object(meta, _PULSEQ_PLAN).get("scans")}
    return {}


def _field_text(field: Parameter, value) -> str | None:
    if value is None:
        return None
    try:
        if field.kind == "bool" and type(value) is bool:
            text = str(value)
        elif field.kind in ("text", "optional_text") and isinstance(value, str) and value.strip():
            text = value
        elif field.kind in ("tuple", "number_or_tuple") and isinstance(value, (list, tuple)):
            if len(value) < 2 or not all(_number(item) for item in value):
                return None
            text = ", ".join(format(item / field.scale, ".15g") for item in value)
        elif field.integer and _number(value) and int(value) == value:
            text = str(int(value))
        elif field.kind in ("number", "optional", "number_or_tuple") and not field.integer and _number(value):
            text = format(value / field.scale, ".15g")
        else:
            return None
        field.parse(text)
    except (ValueError, OverflowError):
        return None
    return text


def recover_legacy_inputs(header: mrd.Header, workflows: dict[str, Workflow]) -> tuple[str, dict[str, str]]:
    """Read the known subset of operator inputs without reading the acquisition stream."""
    name = _sequence_name(header)
    workflow_id = "external_pulseq_file" if name == "pulseq_file" else name
    if workflow_id not in workflows or workflow_id == "external_pulseq_folder":
        raise ValueError("This MRD does not identify a supported QA sequence or routine.")
    values = _legacy_inputs(header, workflow_id, _parameters(header))
    return workflow_id, {field.key: text for field in workflows[workflow_id].parameters
                         if (text := _field_text(field, values.get(field.key))) is not None}
