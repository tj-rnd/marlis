"""Run RARE and DWI with live Cartesian previews and MRD-backed results."""

import json
from functools import lru_cache
from math import prod
from time import monotonic

from pypulseq import Opts

from mrd_io.workflows.adc_mrd import run_adc_mrd
from mrd_io.workflows.dwi_mrd import reconstruct_dwi_mrd, run_dwi_mrd
from mrd_io.workflows.rare_mrd import reconstruct_rare_mrd, run_rare_mrd
from sequences.dwi.adc import build_adc_series
from sequences.dwi.dwi import build_dwi, central_line_b_value, plan_dwi_trs
from sequences.rare.rare import build_rare, plan_rare_trs, reconstruct_rare
from sequences.rare.sampling import rare_sampling

from .preview_plan import SequencePreviewPlan, cartesian_preview
from .workflows import Execution, Progress, RunResult, Values, VolumeView, _sampling_values, _save_run


def _parse_phase_mask(text):
    if text is None:
        return None
    try:
        mask = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Enter the custom phase mask as a JSON array of rows.") from error
    if not isinstance(mask, list):
        raise ValueError("The custom phase mask must be a JSON array of rows.")
    return mask


@lru_cache(maxsize=16)
def _shot_count(n_ph1, n_ph2, etl, order, elliptical, partial_fourier, mask_text):
    _, shots = rare_sampling(n_ph1, n_ph2, etl, order, elliptical, partial_fourier,
                             _parse_phase_mask(mask_text))
    return len(shots)


def cartesian_duration(values: Values) -> float:
    shots = _shot_count(values["n_ph1"], values["n_ph2"], values["etl"], values["order"],
                        values["elliptical"], values["partial_fourier"], values.get("custom_mask"))
    repetitions = (shots + values["n_dummies"]) * values["n_averages"] + values["n_noise"]
    return repetitions * values["tr"]


def cartesian_parameters(values: Values) -> dict:
    parameters = values.copy()
    parameters["custom_mask"] = _parse_phase_mask(values.get("custom_mask"))
    return parameters


def preview_rare(system: Opts, values: Values, scanner=None) -> SequencePreviewPlan:
    parameters = cartesian_parameters(values)
    return cartesian_preview(
        plan_rare_trs(system=system, **parameters),
        build_full=lambda: build_rare(system=system, **parameters).sequence,
    )


def preview_dwi(
    system: Opts, values: Values, scanner=None, *, planner=plan_dwi_trs, builder=build_dwi,
) -> SequencePreviewPlan:
    parameters = cartesian_parameters(values)
    return cartesian_preview(
        planner(system=system, **parameters),
        build_full=lambda: builder(system=system, **parameters).sequence,
    )


def run_rare(execution: Execution, values: Values) -> RunResult:
    plan = build_rare(system=execution.controller.system, **cartesian_parameters(values))
    return _run_cartesian(execution, plan, run_rare_mrd, reconstruct_rare_mrd)


def run_dwi(execution: Execution, values: Values, *, builder=build_dwi) -> RunResult:
    plan = builder(system=execution.controller.system, **cartesian_parameters(values))
    return _run_cartesian(execution, plan, run_dwi_mrd, reconstruct_dwi_mrd,
                          central_b=central_line_b_value(plan))


def run_adc_map(execution: Execution, values: Values) -> RunResult:
    series = build_adc_series(system=execution.controller.system, **cartesian_parameters(values))
    matrix = series[0].plan.sequence.definitions["Matrix"]
    axes = series[0].plan.sequence.definitions["Axes"]
    next_update = 0.0

    def report_window(completed, total):
        nonlocal next_update
        now = monotonic()
        if now >= next_update or completed == total:
            next_update = now + 0.2
            execution.report(Progress(f"ADC map windows: {completed} of {total}", completed, total))

    def report_image(index, image):
        reconstruction = image.reconstruction
        sampling = _sampling_values(image.dwell_s, matrix[0])
        label = f"b = {image.central_b:.3f} s/mm²"
        volume = VolumeView(reconstruction.image, reconstruction.kspace, reconstruction.fov_m,
                            axes, sampling, False, f"DWI · {label}", comparison_key=index)
        execution.report(Progress(f"Reconstructed weighting {index + 1} of {len(series)}",
                                  acquisition_view=volume, acquisition_label=label,
                                  adc_weighting=(index, len(series), image)))

    path, (images, adc) = _save_run(execution, "adc_map", lambda path: run_adc_mrd(
        execution.controller, path, series=series, on_window=report_window, on_image=report_image,
    ))
    volume = VolumeView(adc.values_mm2_per_s, None, images[0].reconstruction.fov_m, axes,
                        _sampling_values(images[0].dwell_s, matrix[0]), False, "ADC map",
                        adc_map=True, comparison_key="adc")
    execution.report(Progress("ADC map ready", acquisition_view=volume, acquisition_label="ADC Map"))
    return RunResult(volume, path.name)


def _run_cartesian(execution, plan, write_mrd, reconstruct_mrd, *, central_b=None):
    definitions = plan.sequence.definitions
    name = definitions["Name"]
    label = name.upper()
    matrix = tuple(definitions["Matrix"])
    requested_dwell = definitions["DwellTime"]
    axes = definitions["Axes"]
    total = len(plan.window_order)
    # Avoid repeatedly running a large 3D FFT on the receiver's callback.
    preview_enabled = max(prod(matrix), total * matrix[0]) <= 1024 ** 2
    samples = []
    preview_started = False
    next_update = 0.0

    def view(reconstruction, dwell, *, partial):
        sampling = _sampling_values(dwell, matrix[0])
        return VolumeView(reconstruction.image, reconstruction.kspace, reconstruction.fov_m,
                          axes, sampling, partial, label, central_b=central_b, comparison_key=0,
                          kspace_in_mv=True, kspace_repetitions=reconstruction.repetitions)

    def receive(window):
        nonlocal next_update, preview_started
        index = window.index + 1
        if preview_enabled:
            samples.append(window.samples)
        now = monotonic()
        image_window = plan.window_order[window.index, 0] == 2
        first_preview = preview_enabled and image_window and not preview_started
        if now < next_update and index != total and not first_preview:
            return
        preview = None
        if preview_enabled and image_window and index < total:
            preview_started = True
            reconstruction = reconstruct_rare(
                samples, plan.window_order[:index], matrix=matrix, n_averages=definitions["Averages"],
                fov_m=definitions["FOV"], requested_dwell_s=requested_dwell, dwell_s=window.dwell_s,
            )
            preview = view(reconstruction, window.dwell_s, partial=True)
        execution.report(Progress(f"{label} windows: {index} of {total}", index, total, view=preview))
        next_update = monotonic() + 0.5

    path, acquisition = _save_run(execution, name, lambda path: write_mrd(
        execution.controller, path, plan=plan, on_window=receive,
    ))
    if acquisition.outcome.status != "completed":
        detail = acquisition.outcome.detail or f"{label} failed."
        raise RuntimeError(f"{detail} Partial MRD: {path}")
    execution.report(Progress(f"Reconstructing {label} from MRD…", total, total))
    reconstruction = reconstruct_mrd(path)
    if reconstruction is None:
        raise RuntimeError(f"{label} reconstruction is unavailable. MRD: {path}")
    final = view(reconstruction, acquisition.windows[0].dwell_s, partial=False)
    return RunResult(final, path.name)
