"""Run SPGR and display the four calibration results by projection axis."""

import numpy as np

from mrd_io.workflows.spgr_mrd import run_spgr_mrd
from sequences.spgr.spgr import build_spgr

from .measurement_workflows import _window_progress
from .workflows import CalibrationField, Curve, CurveTrace, Execution, ResultView, RunResult, Values
from .workflows import _sampling_values, _save_run


_PLOTS = ("Projection", "Flip angle", "Shim corr", "Steady state check")
_TE_LABELS = ("Short TR, TE1", "Long TR, TE1", "Long TR, TE2")
_COLORS = ("#145979", "#ba541e", "#6947a5")


def spgr_duration(values: Values) -> float:
    tr = values["tr_1"]
    return tr * (values["n_dummies"] + 3 * values["n_repetitions"] * (1 + values["tr_2_factor"]))


def spgr_summaries(analysis, metadata, effective_dwell):
    """Return the same four groups for completed acquisition and MRD replay."""
    position_mm = analysis["position_m"] * 1e3
    summary = analysis["summary"]
    sampling = _sampling_values(effective_dwell, len(position_mm))
    axes = tuple(axis.upper() for axis in metadata["projection_axes"])
    phase_to_hz = 1 / (metadata["signal_phase_sign"] * 2 * np.pi * (metadata["te_2"] - metadata["te_1"]))

    def view(title, x_label, y_label, traces, detail=""):
        main = traces[0]
        return ResultView(
            (Curve(title, x_label, y_label, main.x, main.y, traces=tuple(traces), fixed_units=True),),
            detail, sampling,
        )

    projections, flips, shims, steady_states = [], [], [], []
    for index, axis in enumerate(axes):
        projection = [CurveTrace(label, position_mm, np.abs(samples), color)
                      for label, samples, color in zip(_TE_LABELS, analysis["mean"][index], _COLORS, strict=True)]
        projections.append(view(f"{axis} projection", "Position (mm)", "Magnitude (nominal mV)", projection))

        flip = [
            CurveTrace("AFI estimate", position_mm, analysis["flip_deg"][index], _COLORS[0],
                       points=True, line=False),
            CurveTrace("Nominal", position_mm, np.full_like(position_mm, metadata["flip_angle_deg"]), "#687687"),
        ]
        flip_mean = summary["axis_flip_deg"][index]
        if flip_mean is not None:
            flip.append(CurveTrace(f"Mean {flip_mean:.2f}°", position_mm,
                                   np.full_like(position_mm, flip_mean), _COLORS[1]))
        flip_detail = "" if flip_mean is not None else "Flip-angle estimate unavailable."
        flips.append(view(f"{axis} flip angle", "Position (mm)", "Flip angle (°)", flip, flip_detail))

        shim = [CurveTrace("Echo phase difference", position_mm, analysis["phase"][index] * phase_to_hz,
                           _COLORS[0], points=True, line=False)]
        correction = summary["shim_corrections_mT_per_m"][index]
        shim_detail = "No resolved phase fit."
        if correction is not None:
            shim.append(CurveTrace("Linear fit", position_mm, analysis["phase_fit"][index] * phase_to_hz, _COLORS[1]))
            rms = summary["phase_fit_rms_rad"][index]
            shim_detail = f"Shim correction {correction:+.5f} mT/m · Fit RMS {rms:.3f} rad"
        shims.append(view(f"{axis} shim correction", "Position (mm)", "Relative field (Hz)", shim, shim_detail))

        magnitude = np.abs(analysis["profiles"][index, :, :2]).sum(axis=-1)
        repetitions = np.arange(1, len(magnitude) + 1)
        boundary = metadata["discard_repetitions"] + 0.5
        steady = [
            CurveTrace("Short TR", repetitions, magnitude[:, 0], _COLORS[0]),
            CurveTrace("Long TR", repetitions, magnitude[:, 1], _COLORS[1]),
            CurveTrace("Discard boundary", np.array([boundary, boundary]),
                       np.array([0, float(magnitude.max())]), "#687687"),
        ]
        steady_states.append(view(f"{axis} steady state check", "Repetition", "Sum of magnitudes (nominal mV)", steady))

    return tuple((label, ResultView((), "", sampling, axis_views=tuple(zip(axes, views, strict=True))))
                 for label, views in zip(_PLOTS, (projections, flips, shims, steady_states), strict=True))


def spgr_calibration_fields(analysis):
    """Offer both RF and shim proposals together when the analysis resolves both."""
    summary = analysis["summary"]
    if not summary["update_ready"]:
        return ()
    proposed = summary["proposed"]
    return (
        CalibrationField("rf_full_scale_hz", "RF full scale", "Hz", float(proposed["rf_amp_max_hz"])),
        CalibrationField("shims_mt_per_m", "Shim offsets (X, Y, Z)", "mT/m", tuple(proposed["shim_offsets"])),
    )


def run_spgr(execution: Execution, values: Values) -> RunResult:
    if execution.spectrum_sign not in (-1, 1):
        raise ValueError("spgr requires a verified spectrum-to-RF sign.")
    params = dict(values)
    discard = params.pop("discard_repetitions")
    threshold = params.pop("snr_threshold")
    if params["n_repetitions"] - discard < 2:
        raise ValueError("Keep at least two repetitions after the discard boundary.")
    sequence = build_spgr(system=execution.controller.system, **params)
    total = 9 * params["n_repetitions"]

    def acquire(path):
        return run_spgr_mrd(
            execution.controller, path, sequence=sequence,
            rf_full_scale_hz=execution.scanner.rf_full_scale_hz,
            shims_mt_per_m=execution.scanner.shims_mt_per_m,
            signal_phase_sign=execution.spectrum_sign,
            discard_repetitions=discard, snr_threshold=threshold,
            on_window=_window_progress(execution, total),
        )

    path, result = _save_run(execution, "spgr", acquire)
    if result.status != "completed" or result.analysis is None:
        raise RuntimeError(f"{result.detail or 'SPGR acquisition incomplete.'} Saved MRD: {path}")
    ((overview, first), *others) = spgr_summaries(result.analysis, result.metadata, result.dwell_s)
    return RunResult(first, path.name, calibration=spgr_calibration_fields(result.analysis),
                     overview=overview, additional_overviews=tuple(others))
