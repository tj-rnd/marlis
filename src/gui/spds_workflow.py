"""Expose the two SPDS images and their field map in the live and history views."""

from time import monotonic

import numpy as np

from mrd_io.workflows.spds_mrd import run_spds_mrd
from sequences.spds.spds import build_spds, estimate_spds_scan_time

from .workflows import Execution, Progress, RunResult, Values, VolumeView, _sampling_values, _save_run


def _image_label(index, delays_s):
    return f"Image {'AB'[index]} · {delays_s[index] * 1e6:.5g} µs"


def _image_volume(image, *, fov_m, label, dwell_s):
    sampling = _sampling_values(dwell_s, 2)
    return VolumeView(image, None, fov_m, "xyz", sampling, False, label,
                      show_slice_position=True, show_phase=True)


def _field_volume(result):
    field = result.delta_b0_t
    valid = field[np.isfinite(field)]
    bound = float(np.max(np.abs(valid))) if len(valid) else 0.
    bound = bound or 1e-9
    peak_to_peak_ppm = None
    if valid.size >= 2 and result.gamma_hz_per_t is not None:
        reference_t = result.reference_frequency_hz / result.gamma_hz_per_t
        peak_to_peak_ppm = (float(valid.max()) - float(valid.min())) / reference_t * 1e6
    return VolumeView(
        field, None, result.fov_m, "xyz", None, False, "B₀ offset map",
        field_map_levels=(-bound, bound), field_reference_hz=result.reference_frequency_hz,
        show_slice_position=True, orthogonal_planes=field.shape[0] > 1,
        field_peak_to_peak_ppm=peak_to_peak_ppm, allow_interpolation=True,
    )


def spds_result_views(result):
    """Return selectors in acquisition order, with the derived map last."""
    volumes = []
    for index, image in enumerate(result.images):
        label = _image_label(index, result.delays_s)
        volumes.append((label, _image_volume(image, fov_m=result.fov_m, label=label, dwell_s=result.dwell_s)))
    if result.delta_b0_t is not None:
        volumes.append(("B₀ offset map", _field_volume(result)))
    return tuple(volumes)


def spds_duration(values: Values) -> float:
    matrix = values["n_x"], values["n_y"], values["n_z"]
    return estimate_spds_scan_time(matrix, tr=values["tr"],
                                   n_scans=values["n_scans"], n_dummies=values["n_dummies"])


def spds_sampling(values: Values) -> tuple[float, float]:
    return _sampling_values(values["dwell"], 2)


def run_spds(execution: Execution, values: Values) -> RunResult:
    parameters = values.copy()
    threshold = parameters.pop("threshold_fraction")
    plan = build_spds(system=execution.controller.system, **parameters)
    next_update = 0.

    def report_window(completed, total):
        nonlocal next_update
        now = monotonic()
        if now >= next_update or completed * 2 == total or completed == total:
            execution.report(Progress(f"SPDS windows {completed} of {total}", completed, total))
            next_update = now + .2

    def report_image(index, image, dwell_s):
        label = _image_label(index, plan.delays_s)
        volume = _image_volume(image, fov_m=plan.fov_m, label=label, dwell_s=dwell_s)
        execution.report(Progress(f"{label} ready", acquisition_view=volume, acquisition_label=label))

    path, result = _save_run(execution, "spds", lambda path: run_spds_mrd(
        execution.controller, path, plan=plan, reference_frequency_hz=execution.scanner.larmor_hz,
        spectrum_to_rf_sign=execution.spectrum_sign, threshold_fraction=threshold,
        on_window=report_window, on_image=report_image,
    ))
    if result.status != "completed" or result.delta_b0_t is None:
        raise RuntimeError(f"SPDS field map unavailable. MRD: {path}")
    volume = _field_volume(result)
    execution.report(Progress("B₀ offset map ready", acquisition_view=volume, acquisition_label="B₀ offset map"))
    return RunResult(volume, path.name)
