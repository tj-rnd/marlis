"""Run and display the non-imaging inversion-recovery and CPMG measurements."""

import numpy as np

from mrd_io.workflows.relaxation_measurement_mrd import run_relaxation_measurement_mrd
from sequences.relaxometry.t1_measurement import build_t1_measurement, fit_t1_measurement, plan_t1_measurement
from sequences.relaxometry.t2_measurement import build_t2_measurement, fit_t2_measurement

from .measurement_workflows import _window_progress
from .preview_plan import PreviewSelection, SequencePreviewPlan
from .workflows import Curve, Execution, ResultView, RunResult, Values, _sampling_values, _save_run


_BUILDERS = {"t1_measurement": build_t1_measurement, "t2_measurement": build_t2_measurement}


def _sequence_parameters(values):
    return {key: value for key, value in values.items() if key not in ("center_samples", "first_echo", "last_echo")}


def t1_measurement_duration(values: Values) -> float:
    times = values["inversion_times_s"]
    overhead = values["recovery_delay_s"] + values["te"] + values["n_readout"] * values["dwell"] / 2
    return values["n_scans"] * (sum(times) + len(times) * overhead)


def preview_t1_measurement(system, values: Values, scanner=None) -> SequencePreviewPlan:
    plan = plan_t1_measurement(system=system, **_sequence_parameters(values))
    labels = tuple(f"{value * 1000:g} ms" for value in values["inversion_times_s"])
    return SequencePreviewPlan(
        (PreviewSelection("Inversion time", labels),),
        lambda selected: plan.build_tr(selected[0]),
        build_full=plan.build,
    )


def preview_t2_measurement(system, values: Values, scanner=None) -> SequencePreviewPlan:
    parameters = _sequence_parameters(values)
    preview_parameters = {**parameters, "n_repetitions": 1, "n_dummies": 0}
    return SequencePreviewPlan(
        (PreviewSelection("Echo train", ("Acquisition train",)),),
        lambda _selection: build_t2_measurement(system=system, **preview_parameters),
        build_full=lambda: build_t2_measurement(system=system, **parameters),
    )


def _fit_curves(fit, times_ms, quantity, time_name):
    if fit.relaxation_s is None:
        title = f"{quantity} fit unavailable"
        line = None
    else:
        title = f"{quantity} = {fit.relaxation_s * 1000:.5g} ms"
        line = (fit.fit_times_s * 1000, fit.fitted)
    return (Curve(title, f"{time_name} (ms)", "Centre magnitude (mV)", times_ms, fit.magnitude,
                  fit=line, point_name="Measured", fixed_units=True),)


def _phase_curve(times_ms, center, time_name):
    return Curve("Centre phase", f"{time_name} (ms)", "Phase (°)", times_ms, np.angle(center, deg=True),
                 point_name="Measured", y_range=(-180, 180), fixed_units=True)


def _incomplete_view(result, times_ms, time_name, sampling):
    curves = []
    scans = list(result.data)
    if len(result.partial_data):
        scans.append(result.partial_data)
    for scan in scans:
        start = (scan.shape[-1] - result.center_samples) // 2
        center = scan[:, start:start + result.center_samples].mean(axis=-1, dtype=np.complex128)
        curve = Curve("Received echoes", f"{time_name} (ms)", "Centre magnitude (mV)",
                      times_ms[:len(scan)], np.abs(center), point_name="Measured", fixed_units=True)
        curves.append((curve,))
    detail = "Relaxation fit requires a completed acquisition."
    view = ResultView(curves[0] if curves else (), detail, sampling, repetitions=tuple(curves))
    return (("Received echoes", view),)


def relaxation_measurement_views(result):
    t1 = result.sequence_name == "t1_measurement"
    quantity, time_name = ("T₁", "TI") if t1 else ("T₂", "TE")
    times_ms = result.times_s * 1000
    sampling = _sampling_values(result.dwell_s, result.data.shape[-1]) if result.dwell_s is not None else None
    if result.status != "completed":
        return _incomplete_view(result, times_ms, time_name, sampling)

    if t1:
        fits = (fit_t1_measurement(result.times_s, result.data, center_samples=result.center_samples),)
    else:
        fits = tuple(
            fit_t2_measurement(result.times_s, train, center_samples=result.center_samples,
                               first_echo=result.first_echo, last_echo=result.last_echo)
            for train in result.data
        )
    fit_curves = tuple(_fit_curves(fit, times_ms, quantity, time_name) for fit in fits)
    phase_curves = tuple((_phase_curve(times_ms, fit.center_complex, time_name),) for fit in fits)
    detail = f"Complex mean over {result.center_samples} centre samples"
    if not t1:
        detail += f" · Fit echoes {result.first_echo}–{result.last_echo}"
    return (
        (f"{quantity} fit", ResultView(fit_curves[0], detail, sampling, repetitions=fit_curves)),
        ("Centre phase", ResultView(phase_curves[0], detail, sampling, repetitions=phase_curves)),
    )


def run_relaxation_measurement(execution: Execution, values: Values, *, name: str) -> RunResult:
    sequence = _BUILDERS[name](system=execution.controller.system, **_sequence_parameters(values))
    definitions = sequence.definitions
    times = definitions["InversionTimes" if name == "t1_measurement" else "EchoTimes"]
    total = (int(definitions["Scans"]) + int(definitions.get("Dummies", 0))) * len(times)
    path, result = _save_run(execution, name, lambda path: run_relaxation_measurement_mrd(
        execution.controller, path, sequence=sequence,
        center_samples=values["center_samples"], first_echo=values.get("first_echo", 1),
        last_echo=values.get("last_echo"), on_window=_window_progress(execution, total),
    ))
    (label, view), *remaining = relaxation_measurement_views(result)
    return RunResult(view, path.name, overview=label, additional_overviews=tuple(remaining))
