"""Connect RAPID acquisition and MRD-backed diagnostic results to the GUI."""

from math import isfinite
from time import monotonic

from mrd_io.workflows.rapid_mrd import run_rapid_mrd
from sequences.dwi.rapid import build_rapid_series, direction_label, fit_relative_gradient

from .cartesian_workflows import cartesian_parameters
from .rapid_figures import RELATIVE_CORRECTION_TITLE, rapid_figures
from .workflows import CalibrationChoices, CalibrationField, Progress, RunResult, VolumeView, _sampling_values, _save_run


def run_rapid(execution, values):
    execution.report(Progress("Preparing the RAPID protocol"))
    series, direction_ids = build_rapid_series(system=execution.controller.system, **cartesian_parameters(values))
    definitions = series[0].plan.sequence.definitions
    axes = definitions["Axes"]
    scales = execution.scanner.gradient_full_scale_t_per_m
    count = definitions["Matrix"][0]
    next_update = 0.0

    def report_window(completed, total):
        nonlocal next_update
        now = monotonic()
        if now >= next_update or completed == total:
            next_update = now + .2
            execution.report(Progress(f"RAPID windows: {completed} of {total}", completed, total))

    def show_volume(direction, image, data, label, *, adc=False, preliminary=False, comparison_key=None):
        volume = VolumeView(data, None, image.reconstruction.fov_m, axes,
                            _sampling_values(image.dwell_s, count), False,
                            f"{label} · Preliminary" if preliminary else label, adc_map=adc,
                            comparison_key=comparison_key)
        execution.report(Progress(f"{direction_label(direction)} · {label}", acquisition_view=volume,
                                  acquisition_label=label, acquisition_group=direction_label(direction)))

    def report_image(index, direction, image):
        label = f"b = {image.central_b:.3f} s/mm²"
        if direction == 0:
            label += " · Start" if index == 0 else " · End"
        show_volume(direction, image, image.reconstruction.image, label, comparison_key=index)

    path, (images, result) = _save_run(execution, "rapid", lambda path: run_rapid_mrd(
        execution.controller, path, series=series, direction_ids=direction_ids,
        on_window=report_window, on_image=report_image, gradient_full_scale_t_per_m=scales,
        on_map=lambda direction, adc, image: show_volume(direction, image, adc, "ADC map", adc=True, preliminary=True),
    ))
    if result is None:
        raise RuntimeError(f"RAPID did not complete. MRD: {path}")
    for direction, adc in enumerate(result.directional_maps, 1):
        show_volume(direction, images[0], adc, "ADC map", adc=True,
                    comparison_key=f"adc-{direction}")
    execution.report(Progress("Generating RAPID diagnostics from the saved MRD"))
    correction = fit_relative_gradient(result)
    candidates = tuple(tuple(scale * float(ratio) for scale, ratio in zip(scales, row, strict=True))
                       for row in correction.multipliers)
    choices = CalibrationChoices(
        RELATIVE_CORRECTION_TITLE,
        tuple(
            (f"Hold {axis} fixed", CalibrationField("gradient_full_scale_t_per_m",
                                                    "Gradient full scale (X, Y, Z)", "T/m", candidate))
            for axis, candidate in zip("XYZ", candidates, strict=True)
            if all(isfinite(value) and value > 0 for value in candidate)
        ),
    )
    summaries = rapid_figures(result, images[0].reconstruction.fov_m, axes,
                              correction=correction, candidate_scales=candidates)
    title, view = summaries[0]
    return RunResult(view, path.name, overview=title, additional_overviews=summaries[1:],
                     calibration_choices=choices)
