"""Adapt interleaved SPAFI to the desktop and historical result views."""

from time import monotonic

import numpy as np

from mrd_io.workflows.spafi_mrd import run_spafi_mrd
from sequences.spds.spafi import analyze_spafi, build_spafi, estimate_spafi_scan_time, plan_spafi_trs

from .preview_plan import PreviewSelection, SequencePreviewPlan
from .spds_workflow import _field_zero_fill, _image_volume
from .workflows import Execution, Progress, RunResult, Values, VolumeView, _save_run


_MAP_LABEL = "B₁⁺ map"


def spafi_duration(values: Values) -> float:
    matrix = values["n_x"], values["n_y"], values["n_z"]
    return estimate_spafi_scan_time(matrix, tr_1=values["tr_1"], tr_2=values["tr_2"],
                                       n_scans=values["n_scans"], n_dummies=values["n_dummies"])


def preview_spafi(system, values: Values, scanner=None) -> SequencePreviewPlan:
    parameters = {key: value for key, value in values.items() if key != "threshold_fraction"}
    plan = plan_spafi_trs(system=system, **parameters)
    intervals = tuple(f"{name} · {tr * 1000:.5g} ms"
                      for name, tr in zip(("Short TR", "Long TR"), plan.tr_s, strict=True))
    kinds = ("Imaging point", "Dummy TR") if plan.n_dummies else ("Imaging point",)
    return SequencePreviewPlan(
        (
            PreviewSelection("Interval after RF", intervals),
            PreviewSelection("TR type", kinds),
            PreviewSelection("Index", lambda selected: plan.n_dummies if selected[1] else plan.point_count),
        ),
        lambda selected: plan.build_tr(selected[0], selected[2], dummy=bool(selected[1])),
        build_full=lambda: build_spafi(system=system, **parameters).sequence,
    )


def spafi_result_views(
    result, *, threshold_fraction=None, spectrum_to_rf_sign=None, rf_duration_s=None, gamma_hz_per_t=None,
) -> tuple[tuple[str, VolumeView], ...]:
    """Present images in signal-ratio order, followed by the field map."""
    views = []
    for index, image in enumerate(result.images):
        name = ("long", "short")[index]
        label = f"Image after {name} TR · {result.tr_s[1 - index] * 1000:.5g} ms"
        views.append((label, _image_volume(image, fov_m=result.fov_m, label=label, dwell_s=result.dwell_s)))

    field = result.b1_t
    if field is not None:
        valid = field[np.isfinite(field)]
        high = float(valid.max()) if valid.size else 0.0
        def estimate(long, short):
            return analyze_spafi(
                long, short, tr_s=result.tr_s, rf_duration_s=rf_duration_s,
                gamma_hz_per_t=gamma_hz_per_t, threshold_fraction=threshold_fraction,
            )

        zero_fill = None
        if all(type(value) in (int, float) and np.isfinite(value) and value > 0
               for value in (rf_duration_s, gamma_hz_per_t)):
            zero_fill = _field_zero_fill(result.images, threshold_fraction, spectrum_to_rf_sign, estimate)
        view = VolumeView(field, None, result.fov_m, "xyz", None, False, _MAP_LABEL,
                          field_map_levels=(0.0, high or 1e-6), field_map_label="B₁⁺ (µT)",
                          show_slice_position=True, orthogonal_planes=field.shape[0] > 1,
                          allow_interpolation=True, zero_fill=zero_fill)
        views.append((_MAP_LABEL, view))
    return tuple(views)


def run_spafi(execution: Execution, values: Values) -> RunResult:
    parameters = values.copy()
    threshold = parameters.pop("threshold_fraction")
    plan = build_spafi(system=execution.controller.system, **parameters)
    next_update = 0.0

    def report_window(completed, total):
        nonlocal next_update
        now = monotonic()
        if now >= next_update or completed == total:
            execution.report(Progress(f"SPAFI windows {completed} of {total}", completed, total))
            next_update = now + .2

    path, result = _save_run(execution, "spafi", lambda path: run_spafi_mrd(
        execution.controller, path, plan=plan, spectrum_to_rf_sign=execution.spectrum_sign,
        threshold_fraction=threshold, on_window=report_window,
    ))
    if result.status != "completed" or result.b1_t is None:
        raise RuntimeError(f"SPAFI field map unavailable. MRD: {path}")
    views = spafi_result_views(
        result, threshold_fraction=threshold, spectrum_to_rf_sign=execution.spectrum_sign,
        rf_duration_s=plan.rf_duration_s, gamma_hz_per_t=plan.gamma_hz_per_t,
    )
    for label, view in views:
        execution.report(Progress(f"{label} ready", acquisition_view=view, acquisition_label=label))
    return RunResult(views[-1][1], path.name)
