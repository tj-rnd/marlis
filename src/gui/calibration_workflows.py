"""Connect RF and shim calibration routines to the desktop result views."""

from time import monotonic

import numpy as np

from mrd_io.workflows.rabiflops_mrd import run_rabiflops_mrd
from mrd_io.workflows.rabiflops_time_mrd import run_rabiflops_time_mrd
from mrd_io.workflows.shimming_mrd import run_shimming_mrd
from mrd_io.workflows.spin_echo_rabiflops_mrd import run_spin_echo_rabiflops_mrd
from sequences.fid.rabiflops import _rabi_response
from sequences.fid.shimming import shim_search_rounds
from sequences.rabiflops_time import plan_rabiflops_time

from .shimming_views import shim_overviews, shim_trial_view
from .workflows import CalibrationField, Curve, Execution, Progress, ResultView, RunResult, Values, _analyze, _save_run


def _sweep_receiver(execution: Execution, labels: tuple[str, ...], scans: int, *, echo: bool, point: str):
    total = len(labels) * scans
    pending = []
    next_update = 0.0

    def receive(window):
        nonlocal next_update
        pending.append(window)
        index = window.index + 1
        group = (index - 1) // scans
        if len(pending) == scans:
            label = labels[group]
            view = _analyze(pending, echo=echo)
            pending.clear()
            execution.report(Progress(f"Acquired {label}", index, total,
                                      acquisition_view=view, acquisition_label=label))
            next_update = monotonic() + 0.2
        elif monotonic() >= next_update:
            execution.report(Progress(f"Receiving {point} {group + 1} of {len(labels)}", index, total))
            next_update = monotonic() + 0.2

    return receive


def run_rabiflops(execution: Execution, values: Values, *, echo: bool) -> RunResult:
    parameters = values.copy()
    count_amplitudes = parameters.pop("n_amplitudes")
    start, end = parameters.pop("start_percent"), parameters.pop("end_percent")
    percentages = np.linspace(start, end, count_amplitudes)
    labels = tuple(f"RF amplitude {value:.5g}%" for value in percentages)
    receive = _sweep_receiver(execution, labels, parameters["n_scans"], echo=echo, point="amplitude")
    parameters.update(rf_full_scale_hz=execution.scanner.rf_full_scale_hz, on_window=receive)
    if echo:
        name, writer = "spin_echo_rabiflops", run_spin_echo_rabiflops_mrd
        parameters.update(start_percent=start, end_percent=end, n_amplitudes=count_amplitudes)
    else:
        name, writer = "rabiflops", run_rabiflops_mrd
        parameters["amplitudes_percent"] = percentages
    path, result = _save_run(execution, name, lambda path: writer(execution.controller, path, **parameters))
    if result.outcome.status != "completed" or result.analysis is None:
        detail = result.outcome.detail or "Rabiflops did not produce an analysis."
        raise RuntimeError(f"{detail} Partial MRD: {path}")

    analysis = result.analysis
    if echo:
        overview = "Summary"
        response = Curve("Echo response", "Excitation amplitude (%)", "Echo peak (mV)", percentages, analysis.peaks)
        detail = (f"Best excitation: {analysis.best_excitation_percent:.5g}%"
                  f" · Refocusing: {analysis.best_refocusing_percent:.5g}%")
    else:
        overview = "Fit"
        fit = None
        if analysis.fit_parameters is not None:
            fit_count = len(percentages) - parameters["exclude_last"]
            fit_axis = np.linspace(percentages[0], percentages[fit_count - 1], 300)
            fit = (fit_axis, _rabi_response(fit_axis, *analysis.fit_parameters))
        response = Curve("Rabi response", "RF amplitude (%)", "Spectral integral (mV)", percentages, analysis.integrals, fit)
        detail = analysis.fit_detail
        if analysis.rf_90_percent is not None:
            detail = f"90° amplitude: {analysis.rf_90_percent:.5g}% · {detail}"
    proposal = analysis.proposed_rf_full_scale_hz
    changes = () if proposal is None else (CalibrationField("rf_full_scale_hz", "RF full scale", "Hz", proposal),)
    return RunResult(ResultView((response,), detail), path.name, changes, overview)


_RABI_TIME_ANALYSIS_FIELDS = ("integration_width_hz", "phase_width_hz", "exclude_last")


def rabiflops_time_plan(system, values: Values, scanner, *, echo: bool):
    if scanner is None:
        raise ValueError("A scanner profile is required for Rabiflops.")
    parameters = {key: value for key, value in values.items() if key not in _RABI_TIME_ANALYSIS_FIELDS}
    return plan_rabiflops_time(
        system=system, echo=echo, rf_full_scale_hz=scanner.rf_full_scale_hz, **parameters,
    )


def rabiflops_time_label(duration_s: float) -> str:
    return f"RF duration {duration_s * 1e6:.8g} µs"


def rabiflops_time_summary(analysis, *, echo: bool, amplitude_percent: float,
                           refocusing_ratio: float = 2.0, exclude_last: int = 0):
    durations_us = analysis.durations_s * 1e6
    qualifier = "Excitation" if echo else "RF"
    title = "Echo response" if echo else "Rabi response"
    units = "Echo peak (mV)" if echo else "Spectral integral (mV)"
    fit = None
    if analysis.fit_parameters is not None:
        last_fitted = len(durations_us) - 1 - exclude_last
        axis = np.linspace(durations_us[0], durations_us[last_fitted], 300)
        fit = (axis, _rabi_response(axis, *analysis.fit_parameters))
    curve = Curve(title, f"{qualifier} duration (µs)", units, durations_us, analysis.response, fit)
    details = [f"Fixed RF amplitude: {amplitude_percent:.5g}%"]
    if echo:
        details.append(f"Refocusing ratio: {refocusing_ratio:.5g}")
        details.append(f"Strongest echo: {durations_us[analysis.best_index]:.8g} µs excitation")
    if analysis.rf_90_duration_s is not None:
        details.append(f"Estimated 90° duration: {analysis.rf_90_duration_s * 1e6:.5g} µs")
    if analysis.fit_detail:
        details.append(analysis.fit_detail)
    return ("Summary" if echo else "Fit"), ResultView((curve,), " · ".join(details))


def run_rabiflops_time(execution: Execution, values: Values, *, echo: bool) -> RunResult:
    plan = rabiflops_time_plan(execution.controller.system, values, execution.scanner, echo=echo)
    analysis_parameters = {key: values[key] for key in _RABI_TIME_ANALYSIS_FIELDS if key in values}
    labels = tuple(rabiflops_time_label(value) for value in plan.durations_s)
    receive = _sweep_receiver(execution, labels, plan.n_scans, echo=echo, point="duration")
    name = "spin_echo_rabiflops_time" if echo else "rabiflops_time"
    path, result = _save_run(execution, name, lambda path: run_rabiflops_time_mrd(
        execution.controller, path, plan=plan, on_window=receive, **analysis_parameters,
    ))
    if result.outcome.status != "completed" or result.analysis is None:
        detail = result.outcome.detail or "Rabiflops did not produce an analysis."
        raise RuntimeError(f"{detail} Partial MRD: {path}")

    analysis = result.analysis
    overview, view = rabiflops_time_summary(
        analysis, echo=echo, amplitude_percent=plan.amplitude_percent, refocusing_ratio=plan.refocusing_ratio,
        exclude_last=analysis_parameters.get("exclude_last", 0),
    )
    proposal = analysis.proposed_rf_full_scale_hz
    changes = () if proposal is None else (CalibrationField("rf_full_scale_hz", "RF full scale", "Hz", proposal),)
    return RunResult(view, path.name, changes, overview)


def shim_trials(values: Values) -> int:
    start, end = values["start_range_mt_per_m"], values["end_range_mt_per_m"]
    factor = values["range_factor"]
    return 2 + 6 * shim_search_rounds(start, end, factor)


def run_shims(execution: Execution, values: Values, *, builder, echo: bool) -> RunResult:
    if execution.controller_for_offsets is None:
        raise ValueError("The controller cannot apply temporary shim offsets.")
    parameters = values.copy()
    start_from_zero = parameters.pop("start_from_zero", False)
    initial_offsets = (0.0, 0.0, 0.0) if start_from_zero else execution.scanner.shims_mt_per_m
    search = {key: parameters.pop(key) for key in (
        "start_range_mt_per_m", "end_range_mt_per_m", "range_factor",
    )}
    if not echo:
        search["peak_width_hz"] = parameters.pop("peak_width_hz")
    sequence = builder(system=execution.controller.system, **parameters)
    total = shim_trials(values)
    trial = 0
    trials = []

    def on_trial(role):
        nonlocal trial
        trial += 1
        execution.report(Progress(f"Shim trial {trial} · {role}", trial - 1, total))

    def measured(measurement):
        signal = measurement.fid
        dwell = float(2 * signal.time_s[0])  # The first sample is centered at half a dwell.
        record, view = shim_trial_view(
            signal, dwell, echo=echo, role=measurement.role, offsets=measurement.offsets_mt_per_m,
            peak=measurement.peak_magnitude, peak_width=search.get("peak_width_hz", 0.0),
        )
        trials.append(record)
        label = f"Trial {trial} ({measurement.role})"
        execution.report(Progress(label, trial, total, acquisition_view=view, acquisition_label=label))

    path, result = _save_run(execution, sequence.definitions["Name"], lambda path: run_shimming_mrd(
        execution.controller_for_offsets, path, sequence=sequence,
        initial_offsets_mt_per_m=initial_offsets,
        on_trial=on_trial, on_measurement=measured, **search,
    ))
    if result.status != "completed" or result.proposed_offsets_mt_per_m is None:
        raise RuntimeError(f"{result.detail or 'Shimming failed.'} MRD: {path}")
    peak_view, linewidth_view = shim_overviews(trials, echo=echo,
                                               validated_offsets=result.proposed_offsets_mt_per_m)
    changes = (CalibrationField("shims_mt_per_m", "Shim offsets (X, Y, Z)", "mT/m", result.proposed_offsets_mt_per_m),)
    return RunResult(peak_view, path.name, changes, "Peak magnitude", (("Linewidth (FWHM)", linewidth_view),))
