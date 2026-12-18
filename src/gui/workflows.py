"""Describe operator inputs and adapt existing QA workflows for presentation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from inspect import signature
from itertools import count
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Literal, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from acquisition_run import Acquisition, configured_mrd_path, run_acquisition
from control_system.interface import Controller
from mrd_io.workflows.find_larmor_mrd import run_find_larmor_mrd
from run_settings import RunSettings
from scanner.system_settings import ScannerSettings
from sequences.fid.fid import FidAnalysis, _spectral_fwhm, analyze_fid, build_fid
from sequences.fid.shimming import ShimOffsets
from sequences.spin_echo.spin_echo import SpinEchoAnalysis, analyze_spin_echo

from .field_map_display import interpolate_field_slice
from .raw_starting_values import RawPulse, RawStartingValues

if TYPE_CHECKING:
    from pypulseq import Opts

    from mrd_io.workflows.adc_mrd import AdcImage
    from snraware import SnrawareQC
    from snraware.comparison import SnrawareComparison

    from .preview_plan import SequencePreviewPlan


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    scale: float = 1.0
    minimum: int | float | None = None
    integer: bool = False
    default: Value = None
    positive: bool = False
    kind: str = "number"

    def parse(self, text: str) -> Value:
        try:
            if self.kind == "optional_text":
                return text.strip() or None
            if self.kind in ("text", "seq_file", "directory") and (value := text.strip()):
                return value
            if self.kind == "bool" and text.casefold() in ("true", "false"):
                return text.casefold() == "true"
            if self.kind == "optional" and not text.strip():
                return None
            if self.kind == "tuple" or (self.kind == "number_or_tuple" and "," in text):
                values = tuple(float(part.strip()) * self.scale for part in text.split(","))
                if all(isfinite(value) for value in values):
                    return values
                raise ValueError
            if self.kind not in ("number", "optional", "number_or_tuple"):
                raise ValueError
            value = int(text) if self.integer else float(text) * self.scale
            if (isfinite(value) and (not self.positive or value > 0)
                    and (self.minimum is None or value >= self.minimum)):
                return value
        except (ValueError, OverflowError):
            pass
        raise ValueError(f"Enter a valid value for {self.label}.")

    def initial_text(self) -> str:
        if self.default is None:
            return ""
        if isinstance(self.default, tuple):
            return ", ".join(f"{value / self.scale:g}" for value in self.default)
        if self.integer or isinstance(self.default, (str, bool)):
            return str(self.default)
        return f"{self.default / self.scale:g}"


@dataclass(frozen=True)
class CurveMarker:
    label: str
    x: float
    y: float
    symbol: str
    color: str
    size: int


@dataclass(frozen=True)
class CurveSegment:
    left_x: float
    right_x: float
    y: float


@dataclass(frozen=True)
class CurveTrace:
    label: str
    x: NDArray
    y: NDArray
    color: str
    measurement: CurveSegment | None = None
    points: bool = False
    line: bool = True


@dataclass(frozen=True)
class Curve:
    """One plot, with real data or the three components of a complex signal."""

    title: str
    x_label: str
    y_label: str
    x: NDArray
    y: NDArray
    fit: tuple[NDArray, NDArray] | None = None
    point_name: str | None = None
    markers: tuple[CurveMarker, ...] = ()
    traces: tuple[CurveTrace, ...] = ()
    y_range: tuple[float, float] | None = None
    show_legend: bool = True
    fixed_units: bool = False


@dataclass(frozen=True)
class Image:
    title: str
    x_label: str
    y_label: str
    extent: tuple[float, float, float, float]
    magnitude: NDArray
    levels: tuple[float, float]
    colorbar_label: str | None = None
    colorbar_ticks: tuple[float, ...] | None = None
    color_map: str = "viridis"
    colorbar_fit_labels: bool = False
    sample_magnitude_mv: NDArray | None = None
    acquired_rows: NDArray | None = None
    show_kspace_center: bool = False


@dataclass(frozen=True)
class ResultView:
    curves: tuple[Curve, ...]
    detail: str
    effective_sampling: tuple[float, float] | None = None
    image: Image | None = None
    figure: NDArray | None = None
    repetitions: tuple[tuple[Curve, ...], ...] = ()
    axis_views: tuple[tuple[str, ResultView], ...] = ()
    denoised_image: Image | None = None
    snraware_qc: tuple[tuple[str, SnrawareQC], ...] = ()
    q_corrected_image: Image | None = None


@dataclass(frozen=True)
class WindowSeries:
    """A snapshot of the received windows with zero-based view lookup."""

    count: int
    at: Callable[[int], tuple[str, ResultView]]


@dataclass(frozen=True)
class VolumeView:
    image: NDArray
    kspace: NDArray | None
    fov_m: tuple[float, float, float]
    axes: str
    effective_sampling: tuple[float, float] | None
    partial: bool
    sequence_label: str
    adc_map: bool = False
    central_b: float | None = None
    field_map_levels: tuple[float, float] | None = None
    field_reference_hz: float | None = None
    show_slice_position: bool = False
    show_phase: bool = False
    orthogonal_planes: bool = False
    comparison_key: int | str | None = None
    field_peak_to_peak_ppm: float | None = None
    field_map_label: str | None = None
    field_map_scale: float = 1e6
    allow_interpolation: bool = False
    zero_fill: Callable[[int], NDArray] | None = None
    kspace_in_mv: bool = False
    kspace_repetitions: NDArray | None = None

    def slice_count(self, interpolation_factor: int = 1) -> int:
        factor = interpolation_factor if self.allow_interpolation else 1
        return (self.image.shape[0] - 1) * factor + 1

    def plane(self, index: int, *, kspace: bool, phase: bool = False,
              comparison: SnrawareComparison | None = None, interpolation_factor: int = 1) -> ResultView:
        slices = self.image.shape[0]
        factor = interpolation_factor if self.allow_interpolation else 1
        details = []
        if self.show_slice_position:
            position_mm = (index / factor - (slices - 1) / 2) * self.fov_m[2] * 1000 / slices
            details.append(f"{self.axes[2].upper()} = {position_mm:.5g} mm")
        if self.field_reference_hz is not None:
            details.append(f"Relative to the {self.field_reference_hz / 1e6:.6g} MHz receiver carrier")
        if self.central_b is not None:
            details.append(f"Nominal central-line b: {self.central_b:.3f} s/mm²")
        suffix = " (partial)" if self.partial else ""
        if self.adc_map:
            width, height = (dimension * 1000 for dimension in self.fov_m[:2])
            image = Image("ADC map", f"{self.axes[0]} (mm)", f"{self.axes[1]} (mm)",
                          (-width / 2, -height / 2, width, height), self.image[index] * 1000, (-0.5, 3.5),
                          colorbar_label="ADC (10⁻³ mm²/s)",
                          colorbar_ticks=(-0.5, 0, 1, 2, 3, 3.5))
            if self.sequence_label.endswith("Preliminary"):
                details.append("Preliminary mask from the starting reference")
        elif self.field_map_levels is not None:
            width, height = (dimension * 1000 for dimension in self.fov_m[:2])
            low, high = (value * self.field_map_scale for value in self.field_map_levels)
            if self.field_map_label is None:
                label = "ΔB₀ (µT)"
                ticks = (low, low / 2, 0., high / 2, high)
                colors = "CET-D1"
                ppm = self.field_peak_to_peak_ppm
                if ppm is None:
                    details.append("Peak-to-peak ΔB₀ unavailable")
                else:
                    details.append(f"Peak-to-peak ΔB₀ {ppm:.4g} ppm (native map)")
            else:
                label = self.field_map_label
                ticks = tuple(map(float, np.linspace(low, high, 5)))
                colors = "viridis"
            values = interpolate_field_slice(self.image, index, factor)
            image = Image(self.sequence_label, f"{self.axes[0]} (mm)", f"{self.axes[1]} (mm)",
                          (-width / 2, -height / 2, width, height), values * self.field_map_scale, (low, high),
                          colorbar_label=label, colorbar_ticks=ticks, color_map=colors, colorbar_fit_labels=True)
            if not np.isfinite(values).any():
                details.append("No valid estimates on this slice")
        elif phase:
            width, height = (dimension * 1000 for dimension in self.fov_m[:2])
            angle = np.angle(self.image[index])
            image = Image(f"{self.sequence_label} phase{suffix}", f"{self.axes[0]} (mm)", f"{self.axes[1]} (mm)",
                          (-width / 2, -height / 2, width, height), angle, (-np.pi, np.pi),
                          colorbar_label="Phase (rad)", colorbar_ticks=(-np.pi, -np.pi / 2, 0., np.pi / 2, np.pi),
                          color_map="grayscale", colorbar_fit_labels=True)
        elif kspace:
            magnitude = np.abs(self.kspace[index])
            rows, columns = magnitude.shape
            peak = float(magnitude.max())
            # Display a 60 dB range relative to the selected plane's peak.
            relative = magnitude / peak if peak else magnitude
            log_magnitude = 20 * np.log10(np.maximum(relative, 1e-3))
            title = f"K-space magnitude (dB){suffix}"
            if self.kspace_in_mv and np.isfinite(peak) and peak > 0:
                title += f" · 0 dB = {peak:.3g} mV"
            acquired_rows = None
            if self.kspace_repetitions is not None:
                acquired_rows = self.kspace_repetitions[index] > 0
            image = Image(title, "Readout index", "Phase encode 1 index",
                          (-0.5, -0.5, columns, rows), log_magnitude, (-60, 0),
                          sample_magnitude_mv=magnitude if self.kspace_in_mv else None,
                          acquired_rows=acquired_rows, show_kspace_center=True)
        else:
            width, height = (dimension * 1000 for dimension in self.fov_m[:2])
            magnitude = np.abs(self.image[index])
            image = Image(f"{self.sequence_label} magnitude{suffix}", f"{self.axes[0]} (mm)", f"{self.axes[1]} (mm)",
                          (-width / 2, -height / 2, width, height), magnitude,
                          (0, float(magnitude.max()) or 1))
        view = ResultView((), " · ".join(details), self.effective_sampling, image)
        if comparison is None or kspace or phase or self.partial:
            return view

        if self.field_map_levels is not None:
            low, high = image.levels
            high = max(high, comparison.map_peak * self.field_map_scale)
            ticks = tuple(map(float, np.linspace(low, high, 5)))
            image = replace(image, levels=(low, high), colorbar_ticks=ticks)

        def project(volume):
            if self.adc_map:
                values = volume[index] * 1000
                levels = image.levels
            elif self.field_map_levels is not None:
                values = interpolate_field_slice(volume, index, factor) * self.field_map_scale
                levels = image.levels
            else:
                values = np.abs(volume[index])
                levels = (0, float(values.max()) or 1)
            return replace(image, magnitude=values, levels=levels)

        raw = image if comparison.raw is None else project(comparison.raw)
        corrected = None if comparison.q_corrected is None else project(comparison.q_corrected)
        return replace(view, image=raw, q_corrected_image=corrected,
                       denoised_image=project(comparison.image), snraware_qc=comparison.qc)


@dataclass(frozen=True)
class Progress:
    detail: str
    completed: int = 0
    total: int = 0
    view: ResultView | VolumeView | None = None
    acquisition_view: ResultView | VolumeView | None = None
    acquisition_label: str | None = None
    acquisition_group: str | None = None
    window_series: WindowSeries | None = None
    adc_weighting: tuple[int, int, AdcImage] | None = None
    t1_weighting: tuple[int, int, NDArray] | None = None


@dataclass(frozen=True)
class RunResult:
    view: ResultView | VolumeView
    detail: str
    calibration: tuple[CalibrationField, ...] = ()
    overview: str | None = None
    additional_overviews: tuple[tuple[str, ResultView], ...] = ()
    calibration_choices: CalibrationChoices | None = None
    replace_acquisitions: bool = False
    initial_summary: str | None = None
    window_series: WindowSeries | None = None
    starting_values: RawStartingValues | None = None


@dataclass(frozen=True)
class CalibrationField:
    key: str
    label: str
    unit: str
    value: float | tuple[float, ...]


@dataclass(frozen=True)
class CalibrationChoices:
    overview: str
    options: tuple[tuple[str, CalibrationField], ...]


@dataclass(frozen=True)
class Execution:
    controller: Controller
    settings: RunSettings
    scanner: ScannerSettings
    spectrum_sign: Literal[-1, 1] | None
    report: Callable[[Progress], None]
    controller_for_offsets: Callable[[ShimOffsets], Controller] | None = None


Value = int | float | str | bool | tuple[float, ...] | None
Values = dict[str, Value]


@dataclass(frozen=True)
class Workflow:
    name: str
    family: str
    parameters: tuple[Parameter, ...]
    estimate_s: Callable[[Values], float] | None = None
    run: Callable[[Execution, Values], RunResult] | None = None
    sampling: Callable[[Values], tuple[float, float]] | None = None
    calibration: bool = False
    requires_spectrum_sign: bool = False
    adjusts_shims: bool = False
    unavailable: str = ""
    indexed_results: bool = False
    acquisition_count: Callable[[Values], int] | None = None
    preference_name: str | None = None
    nominal_b: Callable[[Values], tuple[float, ...]] | None = None
    qa: bool = False
    snraware_default: bool | None = None
    preset_id: str = ""
    preview: Callable[[Opts, Values, ScannerSettings | None], SequencePreviewPlan] | None = None
    preview_needs_scanner: bool = False


def _save_run(execution, sequence_name, run):
    base = configured_mrd_path(sequence_name, execution.settings)
    path = base
    for suffix in count(2):
        try:
            return path, run(path)
        except FileExistsError as error:
            if error.filename is None or Path(error.filename) != path:
                raise
            path = base.with_stem(f"{base.stem}_{suffix}")


def _sampling_values(dwell: float, samples: int) -> tuple[float, float]:
    if dwell <= 0:
        raise ValueError("Dwell must be positive.")
    return 1e-3 / dwell, samples * dwell * 1e3


def _sampling(values: Values) -> tuple[float, float]:
    return _sampling_values(values["dwell"], values["n_readout"])


def _view(analysis: FidAnalysis | SpinEchoAnalysis, dwell: float, *, echo: bool = False,
          echo_linewidth: bool = False) -> ResultView:
    if isinstance(analysis, SpinEchoAnalysis) and not echo_linewidth:
        detail = f"Echo peak: {analysis.echo_peak:.5g} mV"
    else:
        fwhm = (analysis.fwhm_hz if isinstance(analysis, FidAnalysis)
                else _spectral_fwhm(analysis.frequency_hz, analysis.spectrum))
        width = f"{fwhm:.5g} Hz" if isfinite(fwhm) else "Unavailable"
        detail = f"Linewidth (FWHM): {width}"
    return ResultView(
        (
            Curve("Spin echo" if echo else "FID", "Time (ms)", "Signal (mV)",
                  analysis.time_s * 1e3, analysis.average),
            Curve("Spectrum", "Frequency offset (Hz)", "FFT (a. u.)", analysis.frequency_hz, analysis.spectrum),
        ),
        detail,
        _sampling_values(dwell, analysis.time_s.size),
    )


def _analyze(windows, *, echo: bool = False, echo_linewidth: bool = False) -> ResultView:
    dwell = windows[0].dwell_s
    if any(window.dwell_s != dwell for window in windows):
        raise ValueError("FID analysis requires a common effective dwell.")
    analyze = analyze_spin_echo if echo else analyze_fid
    analysis = analyze(np.stack([window.samples for window in windows]), dwell_s=dwell)
    return _view(analysis, dwell, echo=echo, echo_linewidth=echo_linewidth)


def _check_acquisition(acquisition: Acquisition) -> None:
    if acquisition.outcome.status != "completed":
        detail = acquisition.outcome.detail or "Acquisition failed."
        if acquisition.mrd_path is not None:
            detail += f" Partial MRD: {acquisition.mrd_path}"
        raise RuntimeError(detail)


def _duration(values: Values) -> float:
    return values["tr"] * (values["n_scans"] + values["n_dummies"])


def raw_frequency_parameters(values: Values, scanner: ScannerSettings | None) -> Values:
    """Represent the requested absolute carrier as an offset from the scanner profile."""
    parameters = values.copy()
    frequency = parameters.pop("larmor_hz")
    if frequency is None:
        parameters["freq_offset"] = 0.0
    else:
        if scanner is None:
            raise ValueError("A scanner profile is required for an explicit Larmor frequency.")
        parameters["freq_offset"] = frequency - scanner.larmor_hz
    return parameters


def run_raw_signal(execution: Execution, values: Values, *, builder, echo=False) -> RunResult:
    return _run_single(execution, raw_frequency_parameters(values, execution.scanner),
                       builder=builder, echo=echo, raw=True)


def _run_single(execution: Execution, values: Values, *, builder=build_fid, echo=False, raw=False) -> RunResult:
    sequence = builder(system=execution.controller.system, **values)
    total = values["n_scans"]
    windows = []
    next_update = 0.0

    def receive(window):
        nonlocal next_update
        windows.append(window)
        now = monotonic()
        if now >= next_update and len(windows) < total:
            view = (_analyze(windows, echo=echo, echo_linewidth=echo)
                    if all(item.dwell_s == window.dwell_s for item in windows) else None)
            execution.report(Progress(f"Received {len(windows)} of {total} windows", len(windows), total, view))
            next_update = monotonic() + 0.2
        elif len(windows) == total:
            execution.report(Progress("Finalizing acquisition", total, total))

    acquisition = run_acquisition(execution.controller, sequence, on_window=receive, settings=execution.settings)
    _check_acquisition(acquisition)
    view = _analyze(acquisition.windows, echo=echo, echo_linewidth=echo)
    starting_values = None
    if raw:
        frequency = acquisition.outcome.effective_rx_frequency_hz
        if frequency is None or not isfinite(frequency) or frequency <= 0:
            frequency = execution.scanner.larmor_hz + values["freq_offset"]
        duration = values["rf_duration"]
        excitation = RawPulse(values["rf_exc_percent"] if echo else values["rf_amplitude_percent"], duration)
        starting_values = RawStartingValues(frequency, values["shims_mt_per_m"], excitation)
    return RunResult(view, acquisition.mrd_path.name, starting_values=starting_values)


def _run_calibration(execution: Execution, values: Values, *, echo=False) -> RunResult:
    if execution.spectrum_sign is None:
        raise ValueError("Find Larmor requires a verified spectrum-to-RF sign for the receiver.")
    fid_values = values.copy()
    acquisitions = fid_values.pop("n_acquisitions")
    windows_per_step = fid_values["n_scans"]
    total = acquisitions * windows_per_step
    completed = 0
    next_update = 0.0

    def receive(_window):
        nonlocal completed, next_update
        iteration = completed // windows_per_step + 1
        completed += 1
        if monotonic() >= next_update:
            execution.report(Progress(f"Receiving iteration {iteration} of {acquisitions}", completed, total))
            next_update = monotonic() + 0.2

    def show_iteration(index, result):
        view = _analyze(result.windows, echo=echo)
        details = [view.detail]
        if result.outcome.effective_rx_frequency_hz is not None:
            details.append(f"Effective RX frequency: {result.outcome.effective_rx_frequency_hz:.10g} Hz")
        if result.mrd_path is not None:
            details.append(result.mrd_path.name)
        execution.report(Progress(f"Acquired iteration {index + 1} of {acquisitions}", completed, total,
                                  acquisition_view=replace(view, detail="\n".join(details)),
                                  acquisition_label="Acquisition"))
    name = "spin_echo_find_larmor" if echo else "find_larmor"
    path, calibration = _save_run(execution, name, lambda path: run_find_larmor_mrd(
        execution.controller, path, sequence_name=name, reference_frequency_hz=execution.scanner.larmor_hz,
        spectrum_to_rf_sign=execution.spectrum_sign, n_acquisitions=acquisitions,
        on_window=receive, on_iteration=show_iteration,
        **fid_values,
    ))
    final = calibration.steps[-1]
    proposal = calibration.proposed_frequency_hz
    detail = f"{path.name} · Residual {final.analysis.peak_offset_hz:+.6g} Hz"
    changes = (CalibrationField("larmor_hz", "Larmor frequency", "Hz", proposal),)
    return RunResult(_view(final.analysis.fid, final.acquisition.windows[0].dwell_s, echo=echo), detail, changes)


def _fid_parameters(builder, *, calibration=False) -> tuple[Parameter, ...]:
    defaults = signature(builder).parameters
    fields = (
        ("tr", "TR (ms)", 1e-3, 0, False),
        ("rf_duration", "RF duration (µs)", 1e-6, 0, False),
        ("flip_angle_deg", "Flip angle (°)", 1, None, False),
        ("acq_delay", "Acquisition delay (ms)", 1e-3, 0, False),
        ("n_readout", "Readout samples", 1, 2 if calibration else 1, True),
        ("dwell", "Dwell (µs)", 1e-6, 0, False),
        ("n_scans", "Scans", 1, 1, True),
        ("n_dummies", "Dummy scans", 1, 0, True),
        ("freq_offset", "Frequency offset (Hz)", 1, None, False),
        ("tx_phase_deg", "TX phase (°)", 1, None, False),
    )
    return tuple(Parameter(*field, default=defaults[field[0]].default,
                           positive=field[0] in {"tr", "rf_duration", "dwell"})
                 for field in fields if not (calibration and field[0] == "freq_offset"))


