"""Run and display the IR-RARE and multi-echo relaxometry workflows."""

from time import monotonic

import numpy as np

from mrd_io.workflows.relaxometry_mrd import run_t1_mrd, run_t2_mrd
from sequences.rare.rare import plan_rare_trs
from sequences.relaxometry.mese import build_mese, plan_mese_trs
from sequences.relaxometry.t1_map import build_t1_series, t1_series_times

from .cartesian_workflows import cartesian_duration, cartesian_parameters
from .composite_preview import cartesian_series_preview
from .preview_plan import cartesian_preview
from .workflows import Execution, Progress, RunResult, Values, VolumeView, _sampling_values, _save_run


def t1_acquisition_count(values: Values) -> int:
    return len(t1_series_times(values["inversion_times_s"]))


def t1_duration(values: Values) -> float:
    return cartesian_duration(values) * t1_acquisition_count(values)


def t2_duration(values: Values) -> float:
    # Each MESE TR acquires all echoes at one phase-encoding position.
    return cartesian_duration(values | {"etl": 1})


def _time_label(name: str, time_s: float) -> str:
    return f"{name} = {time_s * 1000:.7g} ms"


def preview_t1_map(system, values: Values, scanner=None):
    parameters = cartesian_parameters(values)
    times = t1_series_times(parameters.pop("inversion_times_s"))

    def plan_volume(index):
        return plan_rare_trs(system=system, inversion_time=times[index], **parameters)

    return cartesian_series_preview(tuple(_time_label("TI", time) for time in times), plan_volume)


def preview_t2_map(system, values: Values, scanner=None):
    parameters = cartesian_parameters(values)
    return cartesian_preview(
        plan_mese_trs(system=system, **parameters),
        build_full=lambda: build_mese(system=system, **parameters).sequence,
    )


def _source_volume(image, fov_m, axes, dwell_s, label, index):
    sampling = _sampling_values(dwell_s, image.shape[-1]) if dwell_s is not None else None
    return VolumeView(image, None, fov_m, axes, sampling, False, label, show_phase=True, comparison_key=index)


def _map_volume(data, fov_m, axes, label, quantity, sequence_name):
    finite = data[np.isfinite(data)]
    maximum = float(finite.max()) if finite.size else 1e-3
    return VolumeView(data, None, fov_m, axes, None, False, label,
                      field_map_levels=(0, maximum), field_map_label=f"{quantity} (ms)",
                      field_map_scale=1e3, comparison_key=sequence_name)


def _labels(sequence_name):
    return ("TI", "T₁") if sequence_name == "t1_map" else ("TE", "T₂")


def relaxometry_result_views(result):
    time_name, quantity = _labels(result.sequence_name)
    views = []
    for index, image in enumerate(result.images):
        label = _time_label(time_name, result.times_s[index])
        views.append((label, _source_volume(image, result.fov_m, result.axes, result.dwell_s, label, index)))
    if result.map_s is not None:
        label = f"{quantity} Map"
        views.append((label, _map_volume(result.map_s, result.fov_m, result.axes, label, quantity,
                                         result.sequence_name)))
    return tuple(views)


def _run_map(execution, *, name, times_s, axes, acquire):
    time_name, quantity = _labels(name)
    next_update = 0.0

    def report_window(completed, total):
        nonlocal next_update
        now = monotonic()
        last_in_image = name == "t1_map" and completed % (total // len(times_s)) == 0
        if now >= next_update or completed == total or last_in_image:
            next_update = now + 0.25
            execution.report(Progress(f"{quantity} windows: {completed} of {total}", completed, total))

    def report_image(index, image, fov_m, dwell_s):
        label = _time_label(time_name, times_s[index])
        volume = _source_volume(image, fov_m, axes, dwell_s, label, index)
        t1_weighting = (index, len(times_s), image) if name == "t1_map" else None
        execution.report(Progress(
            f"{label} ready", acquisition_view=volume, acquisition_label=label, t1_weighting=t1_weighting,
        ))

    path, result = _save_run(execution, name, lambda path: acquire(path, report_window, report_image))
    if result.status != "completed" or result.map_s is None:
        raise RuntimeError(f"{quantity} map unavailable. MRD: {path}")
    label = f"{quantity} Map"
    volume = _map_volume(result.map_s, result.fov_m, result.axes, label, quantity, name)
    execution.report(Progress(f"{quantity} map ready", acquisition_view=volume, acquisition_label=label))
    return RunResult(volume, path.name)


def run_t1_map(execution: Execution, values: Values) -> RunResult:
    series = build_t1_series(system=execution.controller.system, **cartesian_parameters(values))
    return _run_map(
        execution, name="t1_map", times_s=tuple(item.inversion_time_s for item in series),
        axes=series[0].plan.sequence.definitions["Axes"],
        acquire=lambda path, on_window, on_image: run_t1_mrd(
            execution.controller, path, series=series, on_window=on_window, on_image=on_image,
        ),
    )


def run_t2_map(execution: Execution, values: Values) -> RunResult:
    plan = build_mese(system=execution.controller.system, **cartesian_parameters(values))
    return _run_map(
        execution, name="t2_map", times_s=plan.echo_times_s, axes=plan.sequence.definitions["Axes"],
        acquire=lambda path, on_window, on_image: run_t2_mrd(
            execution.controller, path, plan=plan, on_window=on_window, on_image=on_image,
        ),
    )
