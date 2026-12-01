"""Present the Spin Echo 1D projection and receiver noise measurements."""

from time import monotonic

import numpy as np

from mrd_io.workflows.noise_mrd import run_noise_mrd
from mrd_io.workflows.spin_echo_1d_mrd import (
    analyze_spin_echo_1d_mrd, run_gradient_efficiency_mrd, run_spin_echo_1d_mrd,
)
from sequences.noise.noise import DEFAULT_LNA_GAIN_DB, NoiseAnalysis, analyze_noise, build_noise
from sequences.noise.noise_profile import analyze_noise_profile, build_noise_profile
from sequences.spin_echo_1d.gradient_efficiency_1d import ProjectionWidth, phantom_lengths_xyz
from sequences.spin_echo_1d.spin_echo_1d import Projection1D, build_spin_echo_1d

from .workflows import CalibrationField, Curve, CurveSegment, CurveTrace, Execution, Progress, ResultView, RunResult, Values
from .workflows import _check_acquisition, _sampling_values, _save_run


def _window_progress(execution: Execution, total: int):
    next_update = 0.0

    def receive(window):
        nonlocal next_update
        now = monotonic()
        count = window.index + 1
        if now >= next_update or count == total:
            execution.report(Progress(f"Received {count} of {total} windows", count, total))
            next_update = now + 0.2

    return receive


def run_projection(execution: Execution, values: Values) -> RunResult:
    sequence = build_spin_echo_1d(system=execution.controller.system, **values)
    receive = _window_progress(execution, values["n_scans"])
    path, acquisition = _save_run(execution, "spin_echo_1d", lambda path: run_spin_echo_1d_mrd(
        execution.controller, path, sequence=sequence, on_window=receive,
    ))
    _check_acquisition(acquisition)
    projection = analyze_spin_echo_1d_mrd(path)
    if projection is None:
        raise RuntimeError(f"Projection reconstruction is unavailable. MRD: {path}")
    axis = sequence.definitions["Axis"].upper()
    return RunResult(projection_view(projection, axis, acquisition.windows[0].dwell_s), path.name)


def projection_view(projection: Projection1D, axis: str, dwell: float) -> ResultView:
    curves = (
        Curve("Spin echo", "Time (ms)", "Signal", projection.time_s * 1e3, projection.average),
        Curve(f"{axis} projection", "Position (mm)", "Projection", projection.position_m * 1e3, projection.projection),
    )
    detail = f"Effective FOV: {projection.effective_fov_m * 1000:.5g} mm"
    return ResultView(curves, detail, _sampling_values(dwell, projection.average.size))


def _gradient_axes(text: str) -> tuple[str, ...]:
    axes = tuple(axis.strip().lower() for axis in text.split(","))
    if any(axis not in ("x", "y", "z") for axis in axes) or len(set(axes)) != len(axes):
        raise ValueError("Enter distinct axes separated by commas, for example X, Y, Z.")
    return axes


def gradient_trial_count(values: Values) -> int:
    return len(_gradient_axes(values["axes"])) * values["n_iterations"]


_GRADIENT_TRACE_COLORS = ("#0072b2", "#d55e00", "#00865f", "#aa3377", "#775500", "#5555bb")


def gradient_summary_trace(curve: Curve, iteration: int, width: ProjectionWidth) -> CurveTrace:
    label = f"Acquisition {iteration} · Width unavailable"
    measurement = None
    if width.length_m is not None:
        label = f"Acquisition {iteration} · {width.length_m * 1000:.3f} mm"
        measurement = CurveSegment(width.left_edge_m * 1000, width.right_edge_m * 1000, width.threshold)
    color = _GRADIENT_TRACE_COLORS[(iteration - 1) % len(_GRADIENT_TRACE_COLORS)]
    return CurveTrace(label, curve.x, curve.y, color, measurement)


def gradient_axis_summaries(profiles: dict[str, list[CurveTrace]], lengths_xyz: tuple[float, float, float]):
    missing = [axis.upper() for axis, traces in profiles.items() if all(t.measurement is None for t in traces)]
    summaries = []
    for axis in sorted(profiles):
        traces = profiles[axis]
        length_mm = lengths_xyz["xyz".index(axis)] * 1000
        detail = f"Reference phantom length {length_mm:.3f} mm"
        if missing:
            detail += f" · No proposal · Unresolved width on {', '.join(missing)}"
        curve = Curve(f"{axis.upper()} calibration projections", "Position (mm)", "Projection magnitude",
                      traces[0].x, traces[0].y, traces=tuple(traces))
        summaries.append((axis.upper(), ResultView((curve,), detail)))
    return tuple(summaries)


def run_gradient_efficiency(execution: Execution, values: Values) -> RunResult:
    parameters = values.copy()
    axes = _gradient_axes(parameters.pop("axes"))
    lengths_xyz = phantom_lengths_xyz(values["known_length_m"], values["fov_m"])
    total = gradient_trial_count(values)
    windows = total * values["n_scans"]
    next_update = 0.0
    profiles = {axis: [] for axis in axes}

    def receive(count):
        nonlocal next_update
        now = monotonic()
        if now >= next_update or count == windows:
            execution.report(Progress(f"Received {count} of {windows} calibration windows", count, windows))
            next_update = now + 0.2

    def measured(step, position_m, magnitude, dwell):
        axis = step.axis.upper()
        label = f"{axis} · Iteration {step.iteration}"
        curve = Curve(f"{axis} calibration projection", "Position (mm)", "Projection magnitude",
                      position_m * 1000, magnitude)
        profiles[step.axis].append(gradient_summary_trace(curve, step.iteration, step.width))
        length = lengths_xyz["xyz".index(step.axis)]
        width = step.width.length_m
        if width is None:
            detail = step.width.reason
        else:
            detail = (f"Measured width {width * 1000:.3f} mm · Reference {length * 1000:.3f} mm"
                      f" · Full scale {step.current_t_per_m:.5g} → {step.updated_t_per_m:.5g} T/m")
        view = ResultView((curve,), detail, _sampling_values(dwell, len(position_m)))
        completed = (axes.index(step.axis) * values["n_iterations"] + step.iteration) * values["n_scans"]
        execution.report(Progress(label, completed, windows, acquisition_view=view, acquisition_label=label))

    path, result = _save_run(execution, "gradient_efficiency", lambda path: run_gradient_efficiency_mrd(
        execution.controller, path, initial_full_scale_t_per_m=execution.scanner.gradient_full_scale_t_per_m,
        axes=axes, on_window=receive, on_measurement=measured, **parameters,
    ))
    if result.status != "completed":
        raise RuntimeError(f"{result.detail or 'Gradient calibration did not complete.'} Partial MRD: {path}")

    proposal = result.proposed_full_scale_t_per_m
    changes = ()
    if proposal is not None:
        changes = (CalibrationField("gradient_full_scale_t_per_m", "Gradient full scale (X, Y, Z)", "T/m", proposal),)
    summaries = gradient_axis_summaries(profiles, lengths_xyz)
    overview, view = summaries[0]
    return RunResult(view, path.name, changes, overview, summaries[1:], replace_acquisitions=True)


def noise_scan_view(analysis: NoiseAnalysis, index: int, dwell: float) -> ResultView:
    samples = analysis.samples_uv[index]
    spectrum = np.fft.fftshift(np.fft.fft(samples))
    curves = (
        Curve("Acquired noise", "Time (ms)", "Signal (µV)", analysis.time_s * 1e3, samples),
        Curve("Spectrum", "Frequency offset (kHz)", "Spectrum (µV)", analysis.frequency_hz * 1e-3, spectrum),
    )
    detail = (f"RMS (2σ, real) {analysis.twice_real_std_uv[index]:.4f} µV"
              f" · Johnson reference {analysis.johnson_uv:.4f} µV"
              f" · RMS/Johnson {analysis.noise_to_johnson[index]:.3f}×")
    return ResultView(curves, detail, _sampling_values(dwell, analysis.time_s.size))


def run_receiver_noise(execution: Execution, values: Values, *, profile: bool = False) -> RunResult:
    parameters = values.copy()
    fit_order = None
    lna_gain_db = DEFAULT_LNA_GAIN_DB
    if profile:
        fit_order = parameters.pop("fit_order")
        if not 0 <= fit_order < parameters["n_readout"]:
            raise ValueError("Fit order must be nonnegative and below the number of readout samples.")
        builder = build_noise_profile
    else:
        lna_gain_db = parameters.pop("lna_gain_db")
        builder = build_noise
    sequence = builder(system=execution.controller.system, **parameters)
    receive = _window_progress(execution, values["n_scans"])
    # MaRCoS delivers nominal mV. The noise analyses use nominal µV.
    sample_to_uv = 1e3
    path, acquisition = _save_run(execution, sequence.definitions["Name"], lambda path: run_noise_mrd(
        execution.controller, path, sequence=sequence, sample_to_uv=sample_to_uv, fit_order=fit_order,
        lna_gain_db=lna_gain_db, experiment_name=execution.settings.experiment_name or None, on_window=receive,
    ))
    _check_acquisition(acquisition)
    dwell = acquisition.windows[0].dwell_s
    if any(window.dwell_s != dwell for window in acquisition.windows):
        raise ValueError("Noise analysis requires a common effective dwell.")
    samples = np.stack([window.samples for window in acquisition.windows])
    if fit_order is not None:
        result = analyze_noise_profile(samples, dwell_s=dwell, sample_to_uv=sample_to_uv, fit_order=fit_order)
        curves = (Curve("Receiver noise profile", "Frequency offset (kHz)", "Spectral scatter (µV)",
                        result.frequency_hz * 1e-3, result.profile_uv,
                        (result.frequency_hz * 1e-3, result.fitted_uv)),)
        detail = f"Fitted peak offset: {result.peak_offset_hz:.5g} Hz"
    else:
        result = analyze_noise(samples, dwell_s=dwell, sample_to_uv=sample_to_uv, lna_gain_db=lna_gain_db)
        if len(samples) > 1:
            for index in range(len(samples)):
                label = f"Scan {index + 1}"
                execution.report(Progress(label, acquisition_view=noise_scan_view(result, index, dwell),
                                          acquisition_label=label))
        return RunResult(noise_scan_view(result, 0, dwell), path.name)
    return RunResult(ResultView(curves, detail, _sampling_values(dwell, samples.shape[-1])),
                     path.name)
