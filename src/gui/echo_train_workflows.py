"""Present echo trains from live and historical MRDs."""

from mrd_io.workflows.echo_train_mrd import EchoTrainResult, run_echo_train_mrd
from sequences.rare.echo_train_analysis import analyze_echo_train

from .measurement_workflows import _window_progress
from .workflows import Curve, CurveTrace, Execution, ResultView, RunResult, Values, _sampling_values, _save_run


_COLORS = (
    "#145979", "#b35416", "#188044", "#aa3146", "#6947a5",
    "#785441", "#a6367a", "#566174", "#686b00", "#007c8a",
)
_PHASE_RANGE = (-180., 180.)
ECHO_TRAIN_INITIAL_SUMMARY = "Centre phase"


def _curve(title, x_label, y_label, x, rows, label, *, points=False, y_range=None):
    traces = tuple(
        CurveTrace(f"{label} {index + 1}", x, row, _COLORS[index % len(_COLORS)], points=points)
        for index, row in enumerate(rows)
    )
    return Curve(title, x_label, y_label, x, rows[0], traces=traces, y_range=y_range, fixed_units=True)


def echo_train_views(result: EchoTrainResult) -> tuple[tuple[str, ResultView], ...]:
    """Return individual echo plots and centre summaries."""
    analysis = analyze_echo_train(result.data, dwell_s=result.dwell_s, center_samples=result.center_samples)
    time_ms = analysis.time_s * 1000
    sampling = _sampling_values(result.dwell_s, len(time_ms))
    numbers = analysis.echo_numbers
    centre_detail = f"Complex mean over {result.center_samples} samples per echo"
    phase_detail = "Phase is unreliable where signal is weak."

    centre_phase = _curve(
        "Centre phase", "Echo number", "Centre phase (°)", numbers,
        analysis.center_phase_deg, "Repetition", points=True, y_range=_PHASE_RANGE,
    )
    centre_magnitude = _curve(
        "Centre magnitude", "Echo number", "Centre magnitude (mV)", numbers,
        analysis.center_magnitude, "Repetition", points=True,
    )
    magnitudes = tuple(
        (_curve("Individual echoes", "Time from ADC centre (ms)", "Magnitude (mV)", time_ms, rows, "Echo"),)
        for rows in analysis.magnitude
    )
    phases = tuple(
        (_curve("Wrapped phase", "Time from ADC centre (ms)", "Phase (°)", time_ms, rows, "Echo",
                y_range=_PHASE_RANGE),)
        for rows in analysis.phase_deg
    )

    return (
        ("Individual magnitudes", ResultView(magnitudes[0], "", sampling, repetitions=magnitudes)),
        ("Individual phases", ResultView(phases[0], phase_detail, sampling, repetitions=phases)),
        ("Centre magnitude", ResultView((centre_magnitude,), centre_detail, sampling)),
        (ECHO_TRAIN_INITIAL_SUMMARY, ResultView((centre_phase,), centre_detail, sampling)),
    )


def echo_train_parameters(values: Values) -> dict:
    """Pass the sequence parameters without the analysis sample count."""
    return {key: value for key, value in values.items() if key != "center_samples"}


def echo_train_duration(values: Values) -> float:
    return values["tr"] * (values["n_repetitions"] + values["n_dummies"])


def run_echo_train(execution: Execution, values: Values, *, builder) -> RunResult:
    parameters = echo_train_parameters(values)
    center_samples = values["center_samples"]
    sequence = builder(system=execution.controller.system, **parameters)
    total = (parameters["n_repetitions"] + parameters["n_dummies"]) * int(sequence.definitions["ETL"])
    path, result = _save_run(execution, sequence.definitions["Name"], lambda path: run_echo_train_mrd(
        execution.controller, path, sequence=sequence, center_samples=center_samples,
        on_window=_window_progress(execution, total),
    ))
    (label, view), *other = echo_train_views(result)
    return RunResult(
        view, path.name, overview=label, additional_overviews=tuple(other),
        initial_summary=ECHO_TRAIN_INITIAL_SUMMARY,
    )
