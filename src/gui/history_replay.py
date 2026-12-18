"""Reconstruct historical desktop results from a read-only snapshot of an MRD."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import groupby
import json
from math import isfinite
from pathlib import Path
import struct

import mrd
import numpy as np

from mrd_io import MrdRun, effective_dwell_s, read_mrd
from mrd_io.map_revisions import MapProduct, append_map_revision, read_map_revisions
from mrd_io.workflows.adc_mrd import read_dwi_series_mrd
from mrd_io.workflows.dwi_mrd import read_dwi_encoding_mrd, reconstruct_dwi_mrd
from mrd_io.workflows.echo_train_mrd import read_echo_train_mrd
from mrd_io.workflows.pulseq_file_mrd import read_pulseq_file_mrd
from mrd_io.workflows.rare_mrd import reconstruct_rare_mrd
from mrd_io.workflows.rabiflops_mrd import analyze_rabiflops_mrd
from mrd_io.workflows.rabiflops_time_mrd import analyze_rabiflops_time_mrd, rabiflops_time_metadata
from mrd_io.workflows.relaxation_measurement_mrd import read_relaxation_measurement_mrd
from mrd_io.workflows.relaxometry_mrd import RelaxometryResult, read_relaxometry_mrd
from mrd_io.workflows.shimming_mrd import read_shimming_mrd
from mrd_io.workflows.spin_echo_1d_mrd import analyze_spin_echo_1d_mrd, gradient_phantom_lengths_m
from mrd_io.workflows.spin_echo_rabiflops_mrd import analyze_spin_echo_rabiflops_mrd
from mrd_io.workflows.spafi_mrd import read_spafi_mrd
from mrd_io.workflows.spds_mrd import read_spds_mrd
from mrd_io.workflows.spgr_mrd import read_spgr_mrd
from sequences.dwi.adc import DEFAULT_ADC_THRESHOLD_FRACTION, fit_adc_map
from sequences.dwi.rapid import (
    DEFAULT_RAPID_THRESHOLD_FRACTION, analyze_rapid, direction_label, directional_adc, fit_relative_gradient,
)
from sequences.fid.fid import analyze_fid
from sequences.fid.find_larmor import analyze_find_larmor
from sequences.fid.rabiflops import _rabi_response
from sequences.fid.shimming import analyze_shimming
from sequences.noise.noise import analyze_noise
from sequences.noise.noise_profile import analyze_noise_profile
from sequences.relaxometry.mese import DEFAULT_T2_NOISE_MULTIPLIER, DEFAULT_T2_THRESHOLD_FRACTION, fit_t2_map
from sequences.relaxometry.t1_map import DEFAULT_T1_THRESHOLD_FRACTION, fit_t1_map
from sequences.spds.reconstruction import analyze_spds
from sequences.spds.spafi import analyze_spafi
from sequences.spin_echo.shimming_se import _analyze_echo_peak
from sequences.spin_echo.spin_echo import analyze_spin_echo
from sequences.spin_echo_1d.gradient_efficiency_1d import _calibration_profile, _measure_profile
from snraware.comparison import SnrawareComparison
from snraware.mrd_storage import read_snraware_stages
from snraware.processing import background_roi_reference, qc_view_reflections, reconstruct_relaxometry_source
from snraware.qc_archive import read_snraware_qc

from .acquisition_parameters import AcquisitionParameters, acquisition_parameters
from .calibration_workflows import rabiflops_time_label, rabiflops_time_summary
from .echo_train_workflows import echo_train_initial_summary, echo_train_views
from .external_workflows import pulseq_window_series
from .measurement_workflows import gradient_axis_summaries, gradient_summary_trace, noise_scan_view, projection_view
from .rapid_figures import rapid_figures
from .relaxation_measurement_workflows import relaxation_measurement_views
from .relaxometry_workflows import relaxometry_result_views
from .spafi_workflow import spafi_result_views
from .spds_workflow import spds_result_views
from .spgr_workflow import spgr_calibration_fields, spgr_summaries
from .shimming_views import shim_overviews, shim_trial_view
from .workflows import CalibrationField, Curve, ResultView, VolumeView, WindowSeries, _sampling_values, _view


@dataclass(frozen=True)
class MapThreshold:
    label: str
    original: float
    maximum: float
    recalculate: Callable[[float], "HistoryResult"]


@dataclass(frozen=True)
class AdcHistorySource:
    b_values: tuple[float, ...]
    images: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class HistoryResult:
    sequence_name: str
    status: str
    view: ResultView | VolumeView | None = None
    acquisitions: tuple[tuple[str, ResultView], ...] = ()
    volumes: tuple[tuple[str | None, str, VolumeView], ...] = ()
    summaries: tuple[tuple[str, ResultView], ...] = ()
    calibration_options: tuple[tuple[str, tuple[CalibrationField, ...]], ...] = ()
    detail: str = ""
    scanner_profile: dict | None = None
    initial_summary: str | None = None
    window_series: WindowSeries | None = None
    snraware: dict[int | str, SnrawareComparison] = field(default_factory=dict)
    map_threshold: MapThreshold | None = None
    preview_threshold: float | None = None
    map_versions: tuple[str, ...] = ()
    map_version: int = 0
    measurement_id: str | None = None
    relaxometry: RelaxometryResult | None = None
    adc_source: AdcHistorySource | None = None
    acquisition_parameters: AcquisitionParameters | None = None


_SIGNALS = {"fid", "fid_raw", "spin_echo", "spin_echo_raw"}
_FREQUENCY = {"find_larmor", "spin_echo_find_larmor"}
_SHIMS = {"shimming", "spin_echo_shimming"}
_RF = {"rabiflops", "spin_echo_rabiflops"}
_NOISE = {"noise", "noise_profile"}
_DIFFUSION_SERIES = {"adc_map", "rapid"}
_RELAXOMETRY_MAPS = {"t1_map", "t2_map"}
_SNRAWARE = {"rare", "dwi"}
_CALIBRATION_FIELDS = {
    "larmor_hz": ("Larmor frequency", "Hz"),
    "rf_full_scale_hz": ("RF full scale", "Hz"),
    "gradient_full_scale_t_per_m": ("Gradient full scale (X, Y, Z)", "T/m"),
    "shims_mt_per_m": ("Shim offsets (X, Y, Z)", "mT/m"),
}


def _offer_threshold(archived, label, original, refit):
    def recalculate(value):
        if not isfinite(value) or not 0 <= value <= control.maximum:
            raise ValueError(f"{label} must be between 0 and {control.maximum:g}.")
        result = archived if value == original else refit(value)
        return replace(result, map_threshold=control, preview_threshold=None if value == original else value)

    control = MapThreshold(label, original, max(99.99, original), recalculate)
    return replace(archived, map_threshold=control)


def _metadata(run):
    params = run.header.user_parameters
    return {item.name: item.value for items in (
        params.user_parameter_long, params.user_parameter_double, params.user_parameter_string,
    ) for item in items}


def _stack(windows):
    dwell = effective_dwell_s(windows[0])
    shape = windows[0].data.shape
    if shape[0] != 1 or any(window.data.shape != shape or effective_dwell_s(window) != dwell
                            for window in windows):
        raise ValueError("Windows must share one receiver channel, shape and dwell.")
    return np.stack([window.data[0] for window in windows]), dwell


def _signal(windows, *, echo, echo_linewidth=False):
    samples, dwell = _stack(windows)
    analyze = analyze_spin_echo if echo else analyze_fid
    return _view(analyze(samples, dwell_s=dwell), dwell, echo=echo, echo_linewidth=echo_linewidth)


def _calibration(key, value, *, title="Calibration result"):
    label, unit = _CALIBRATION_FIELDS[key]
    return ((title, (CalibrationField(key, label, unit, value),)),)


def _archived_options(run):
    choices = []
    for option in run.calibration_proposals:
        fields = []
        for item in option["fields"]:
            key, value = item["key"], item["value"]
            if key not in _CALIBRATION_FIELDS:
                break
            label, unit = _CALIBRATION_FIELDS[key]
            if isinstance(value, list):
                value = tuple(value)
            fields.append(CalibrationField(key, label, unit, value))
        else:
            if fields:
                choices.append((option["label"], tuple(fields)))
    return tuple(choices)


def _frequency(run, base, meta):
    echo = base.sequence_name.startswith("spin_echo")
    prefix = "qa.find_larmor."
    scans = meta.get(prefix + "scans_per_iteration")
    iterations = meta.get(prefix + "iterations")
    if scans is None or iterations is None:
        view = _signal(run.acquisitions, echo=echo)
        return replace(base, view=view, detail="This file predates saved receive-frequency metadata.")
    if scans < 1 or iterations < 2:
        raise ValueError("Invalid Find Larmor dimensions.")
    acquisitions = []
    frequencies = []
    for index, group in groupby(run.acquisitions, key=lambda adc: adc.head.idx.set):
        windows = tuple(group)
        if index != len(acquisitions) or index >= iterations or len(windows) > scans:
            raise ValueError("Invalid Find Larmor acquisition grouping.")
        words = windows[0].head.user_int[2:]
        if len(words) not in (2, 4) or any(
            window.head.idx.repetition != scan or window.head.user_int[2:] != words
            for scan, window in enumerate(windows)
        ):
            raise ValueError("Inconsistent Find Larmor acquisition metadata.")
        if len(windows) < scans:
            if index + 1 != len({window.head.idx.set for window in run.acquisitions}):
                raise ValueError("An incomplete Find Larmor iteration must be last.")
            break
        view = _signal(windows, echo=echo)
        frequency = None
        if len(words) == 4:
            frequency, = struct.unpack(">d", struct.pack(">2i", *words[2:]))
        if frequency is not None and isfinite(frequency) and frequency > 0:
            detail = f"{view.detail}\nEffective RX frequency: {frequency:.10g} Hz"
            sign = meta.get(prefix + "spectrum_to_rf_sign")
            if sign in (-1, 1):
                samples, dwell = _stack(windows)
                result = analyze_find_larmor(
                    samples, dwell_s=dwell, effective_rx_frequency_hz=frequency, spectrum_to_rf_sign=sign,
                )
                detail += f"\nResidual {result.peak_offset_hz:+.6g} Hz"
            view = replace(view, detail=detail)
        else:
            frequency = None
        frequencies.append(frequency)
        acquisitions.append(("Acquisition", view))
    if run.status == "completed" and len(acquisitions) != iterations:
        raise ValueError("Completed Find Larmor has incomplete iterations.")
    options = ()
    if run.status == "completed" and all(frequency is not None for frequency in frequencies):
        options = _calibration("larmor_hz", frequencies[-1])
    return replace(base, acquisitions=tuple(acquisitions), calibration_options=options)


def _shimming(run, base, meta):
    echo = base.sequence_name.startswith("spin_echo")
    _, trials = read_shimming_mrd(run)
    scans = meta["qa.shimming.scans_per_trial"]
    peak_width = meta.get("qa.shimming.peak_width_hz", 0.0)
    acquisitions, measured = [], []
    for trial in trials:
        if len(trial.windows) < scans:
            continue
        samples, dwell = _stack(trial.windows)
        if echo:
            signal, peak = _analyze_echo_peak(samples, dwell_s=dwell)
        else:
            signal, peak = analyze_shimming(samples, dwell_s=dwell, peak_width_hz=peak_width)
        record, view = shim_trial_view(signal, dwell, echo=echo, role=trial.role, offsets=trial.offsets_mt_per_m,
                                       peak=peak, peak_width=peak_width)
        measured.append(record)
        acquisitions.append((f"Trial {trial.index + 1} ({trial.role})", view))
    if not acquisitions:
        return base
    if run.status != "completed":
        return replace(base, acquisitions=tuple(acquisitions))
    validated = trials[-1].offsets_mt_per_m
    options = _calibration("shims_mt_per_m", validated) if measured[-1].peak > 0 else ()
    peak_view, width_view = shim_overviews(measured, echo=echo, validated_offsets=validated)
    summaries = (("Peak magnitude", peak_view), ("Linewidth (FWHM)", width_view))
    return replace(base, acquisitions=tuple(acquisitions), summaries=summaries, calibration_options=options)


def _rabiflops(run, base, meta):
    echo = base.sequence_name.startswith("spin_echo")
    prefix = "qa.spin_echo_rabiflops." if echo else "qa.rabiflops."
    amplitude = prefix + ("excitation_percent." if echo else "amplitude_percent.")
    indices = sorted(int(name.removeprefix(amplitude)) for name in meta if name.startswith(amplitude))
    percentages = np.array([meta[f"{amplitude}{i}"] for i in indices])
    scans = meta[prefix + ("scans" if echo else "scans_per_amplitude")]
    if scans < 1 or len(percentages) < 2:
        raise ValueError("Invalid Rabiflops dimensions.")
    acquisitions = []
    for index, group in groupby(run.acquisitions, key=lambda adc: adc.head.idx.set):
        windows = tuple(group)
        if index != len(acquisitions) or index >= len(percentages) or len(windows) > scans or any(
            window.head.idx.repetition != i for i, window in enumerate(windows)
        ):
            raise ValueError("Invalid RF amplitude grouping.")
        if len(windows) < scans:
            break
        acquisitions.append((f"RF amplitude {percentages[index]:.5g}%", _signal(windows, echo=echo)))
    restored = replace(base, acquisitions=tuple(acquisitions))
    if run.status != "completed":
        return restored
    if echo:
        analysis = analyze_spin_echo_rabiflops_mrd(run)
        label = "Summary"
        curve = Curve("Echo response", "Excitation amplitude (%)", "Echo peak (mV)", percentages, analysis.peaks)
        detail = (f"Best excitation: {analysis.best_excitation_percent:.5g}%"
                  f" · Refocusing: {analysis.best_refocusing_percent:.5g}%")
    else:
        analysis = analyze_rabiflops_mrd(run)
        label = "Fit"
        fit = None
        if analysis.fit_parameters is not None:
            fitted = percentages[:len(percentages) - meta[prefix + "exclude_last"]]
            x = np.linspace(fitted[0], fitted[-1], 300)
            fit = (x, _rabi_response(x, *analysis.fit_parameters))
        curve = Curve("Rabi response", "RF amplitude (%)", "Spectral integral (mV)", percentages, analysis.integrals, fit)
        detail = analysis.fit_detail
        if analysis.rf_90_percent is not None:
            detail = f"90° amplitude: {analysis.rf_90_percent:.5g}% · {detail}"
    value = analysis.proposed_rf_full_scale_hz
    options = () if value is None else _calibration("rf_full_scale_hz", value)
    return replace(restored, summaries=((label, ResultView((curve,), detail)),), calibration_options=options)


def _rabiflops_time(run, base, _meta):
    settings = rabiflops_time_metadata(run)
    acquisitions = []
    for index, group in groupby(run.acquisitions, key=lambda adc: adc.head.idx.set):
        windows = tuple(group)
        label = rabiflops_time_label(settings.durations_s[index])
        if len(windows) < settings.n_scans:
            label += " (partial)"
        acquisitions.append((label, _signal(windows, echo=settings.echo)))
    restored = replace(base, acquisitions=tuple(acquisitions))
    if run.status != "completed":
        return restored
    analysis = analyze_rabiflops_time_mrd(run)
    label, view = rabiflops_time_summary(
        analysis, echo=settings.echo, amplitude_percent=settings.amplitude_percent,
        refocusing_ratio=settings.refocusing_ratio, exclude_last=settings.exclude_last,
    )
    value = analysis.proposed_rf_full_scale_hz
    options = () if value is None else _calibration("rf_full_scale_hz", value)
    return replace(restored, summaries=((label, view),), calibration_options=options)


def _projection(run, base, meta):
    analysis = analyze_spin_echo_1d_mrd(run, allow_partial=True)
    axis = meta["qa.spin_echo_1d.axis"].upper()
    dwell = effective_dwell_s(run.acquisitions[0])
    return replace(base, view=projection_view(analysis, axis, dwell))


def _gradient_efficiency(run, base, meta):
    prefix = "qa.spin_echo_1d."
    original = [meta[f"{prefix}initial_{axis}_t_per_m"] for axis in "xyz"]
    estimates = original.copy()
    axes = meta[prefix + "axes"].split(",")
    iterations = int(meta[prefix + "n_iterations"])
    lengths_xyz = gradient_phantom_lengths_m(meta)
    fov = meta[prefix + "fov_m"]
    requested_dwell = meta[prefix + "requested_dwell_s"]
    threshold = meta[prefix + "threshold_fraction"]
    noise_sigma = meta[prefix + "noise_sigma"]
    measured = set()
    profiles = {axis: [] for axis in axes}
    records = [(index, tuple(items)) for index, items
               in groupby(run.acquisitions, key=lambda adc: adc.head.idx.set)]
    acquisitions = []
    for index, windows in records:
        if index != len(acquisitions) or iterations < 1 or index >= len(axes) * iterations:
            raise ValueError("Invalid gradient efficiency trial grouping.")
        axis, number = axes[index // iterations], index % iterations + 1
        xyz = "xyz".index(axis)
        known = lengths_xyz[xyz]
        words = windows[0].head.user_int[2:]
        if len(words) != 2 or any(window.head.idx.user != [xyz, number] or window.head.idx.repetition != i
                                  or window.head.user_int[2:] != words
               for i, window in enumerate(windows)):
            raise ValueError("Invalid gradient efficiency trial metadata.")
        commanded_fov, = struct.unpack(">d", struct.pack(">2i", *words))
        if not isfinite(commanded_fov) or commanded_fov <= 0:
            raise ValueError("Invalid commanded gradient efficiency FOV.")
        samples, dwell = _stack(windows)
        position, profile = _calibration_profile(samples, dwell, fov, requested_dwell)
        width = _measure_profile(position, profile, threshold, noise_sigma)
        label = f"{axis.upper()} · Iteration {number}"
        curve = Curve(f"{axis.upper()} calibration projection", "Position (mm)", "Projection magnitude",
                      position * 1000, profile)
        profiles[axis].append(gradient_summary_trace(curve, number, width))
        detail = width.reason
        if width.length_m is not None:
            current = original[xyz] * (commanded_fov / fov)
            estimates[xyz] = current * width.length_m / known
            measured.add(axis)
            detail = (f"Measured width {width.length_m * 1000:.3f} mm · Reference {known * 1000:.3f} mm"
                      f" · Full scale {current:.5g} → {estimates[xyz]:.5g} T/m")
        acquisitions.append((label, ResultView((curve,), detail, _sampling_values(dwell, len(position)))))
    complete = run.status == "completed" and len(records) == len(axes) * iterations
    summaries = gradient_axis_summaries(profiles, lengths_xyz) if complete else ()
    options = ()
    if (complete and len(measured) == len(axes)
            and len({len(windows) for _, windows in records}) == 1
            and all(isfinite(value) and value > 0 for value in estimates)):
        options = _calibration("gradient_full_scale_t_per_m", tuple(estimates))
    return replace(base, acquisitions=() if complete else tuple(acquisitions),
                   summaries=summaries, calibration_options=options)


def _noise(run, base, meta):
    samples, dwell = _stack(run.acquisitions)
    scale = meta["qa.noise.sample_to_uv"]
    if base.sequence_name == "noise_profile":
        if len(samples) < 2:
            x = (np.arange(samples.shape[-1]) + 0.5) * dwell * 1000
            curve = Curve("Noise (first window)", "Time (ms)", "Signal (µV)", x, samples[0] * scale)
            return replace(base, view=ResultView((curve,), "Waiting for enough ADC windows to fit the noise profile.",
                                                 _sampling_values(dwell, samples.shape[-1])))
        analysis = analyze_noise_profile(samples, dwell_s=dwell, sample_to_uv=scale,
                                         fit_order=meta["qa.noise.fit_order"])
        freq = analysis.frequency_hz * 1e-3
        curves = (Curve("Receiver noise profile", "Frequency offset (kHz)", "Spectral scatter (a. u.)",
                        freq, analysis.profile_uv, (freq, analysis.fitted_uv)),)
        detail = f"Fitted peak offset: {analysis.peak_offset_hz:.5g} Hz"
    else:
        analysis = analyze_noise(samples, dwell_s=dwell, sample_to_uv=scale,
                                 lna_gain_db=meta["qa.noise.lna_gain_db"],
                                 temperature_k=meta["qa.noise.temperature_k"],
                                 resistance_ohm=meta["qa.noise.resistance_ohm"])
        if len(samples) == 1:
            return replace(base, view=noise_scan_view(analysis, 0, dwell))
        acquisitions = tuple((f"Scan {index + 1}", noise_scan_view(analysis, index, dwell))
                             for index in range(len(samples)))
        return replace(base, acquisitions=acquisitions)
    return replace(base, view=ResultView(curves, detail, _sampling_values(dwell, samples.shape[-1])))


_NON_IMAGE = mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA


def _cartesian(run, base, meta):
    first = next((window for window in run.acquisitions if not window.head.flags & _NON_IMAGE), None)
    if first is None:
        return replace(base, detail="Waiting for image data.")
    dwi = base.sequence_name == "dwi"
    reconstruct = reconstruct_dwi_mrd if dwi else reconstruct_rare_mrd
    rec = reconstruct(run, allow_partial=True)
    central_b = None
    if dwi:
        encoding = read_dwi_encoding_mrd(run)
        # The saved line order is the same order used by central_line_b_value.
        center = (np.asarray(rec.image.shape[:2]) - 1) / 2
        index = np.argmin(np.sum((encoding.phase_indices - center) ** 2, axis=1))
        central_b = float(np.trace(encoding.b_matrices_s_per_mm2[index]))
    volume = VolumeView(rec.image, rec.kspace, rec.fov_m, meta["qa.rare.read_ph1_ph2_axes"],
                        _sampling_values(effective_dwell_s(first), rec.image.shape[-1]),
                        run.status != "completed", base.sequence_name.upper(), central_b=central_b,
                        comparison_key=0, kspace_in_mv=base.scanner_profile is not None,
                        kspace_repetitions=rec.repetitions)
    return replace(base, view=volume)


def _diffusion_series(path, run, base):
    images, metadata, status = read_dwi_series_mrd(run, sequence_name=base.sequence_name)
    if not images:
        return replace(base, detail="Waiting for a complete diffusion volume.")
    axes = metadata["axes"]
    rapid = base.sequence_name == "rapid"

    def volume(image, data, label, *, adc=False, comparison_key=None):
        rec = image.reconstruction
        return VolumeView(data, None if adc else rec.kspace, rec.fov_m, axes,
                          _sampling_values(image.dwell_s, rec.image.shape[-1]), False, label,
                          adc_map=adc, comparison_key=comparison_key)

    volumes = []
    directions = []
    for index, (entry, image) in enumerate(zip(metadata["weightings"], images)):
        label = f"b = {image.central_b:.3f} s/mm²"
        group = None
        if rapid:
            direction = entry["direction_id"]
            directions.append(direction)
            group = direction_label(direction)
            if not direction:
                label += " · Start" if entry["reference"] == "start" else " · End"
        volumes.append((group, label, volume(image, image.reconstruction.image, f"DWI · {label}",
                                             comparison_key=index)))
    restored = replace(base, volumes=tuple(volumes))
    if status != "completed":
        if rapid:
            reference = images[0].reconstruction.image
            for direction, group in groupby(zip(directions, images), key=lambda entry: entry[0]):
                acquired = [image for _, image in group]
                expected = sum(entry["direction_id"] == direction for entry in metadata["weightings"])
                if not direction or len(acquired) < 2 or len(acquired) != expected:
                    continue
                b = [image.central_b for image in acquired]
                if len(set(b)) < 2:
                    continue
                data = [image.reconstruction.image for image in acquired]
                adc = directional_adc(reference, data, b)
                volumes.append((direction_label(direction), "ADC map",
                                volume(acquired[0], adc, "ADC map · Preliminary", adc=True)))
        return _with_snraware(path, run, replace(restored, volumes=tuple(volumes)))
    b_values = [image.central_b for image in images]
    data = [image.reconstruction.image for image in images]
    if not rapid:
        restored = replace(restored, adc_source=AdcHistorySource(tuple(b_values), tuple(data)))

    def fit_adc(volumes, fraction):
        b, ordered = zip(*sorted(zip(b_values, volumes, strict=True), key=lambda item: item[0]))
        return fit_adc_map(ordered, b, threshold_fraction=fraction).values_mm2_per_s

    def render(fraction, *, preview=False):
        selected = volumes.copy()
        if not rapid:
            adc = fit_adc(data, fraction)
            selected.append((None, "ADC Map", volume(images[0], adc, "ADC map", adc=True, comparison_key="adc")))
            return replace(restored, volumes=tuple(selected))
        try:
            result = analyze_rapid(data, directions, b_values, threshold_fraction=fraction)
            correction = fit_relative_gradient(result)
            scales = metadata.get("gradient_full_scale_t_per_m")
            candidates = None
            options = ()
            if scales is not None and len(scales) == 3:
                candidates = tuple(tuple(scale * float(ratio) for scale, ratio in zip(scales, row, strict=True))
                                   for row in correction.multipliers)
                if not preview:
                    options = tuple(
                        _calibration("gradient_full_scale_t_per_m", candidate, title=f"Hold {axis} fixed")[0]
                        for axis, candidate in zip("XYZ", candidates, strict=True)
                        if all(isfinite(item) and item > 0 for item in candidate)
                    )
            summaries = rapid_figures(result, images[0].reconstruction.fov_m, axes,
                                      correction=correction, candidate_scales=candidates)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            if preview:
                raise
            return replace(restored, detail=f"RAPID diagnostics unavailable: {error}")
        for direction, adc in enumerate(result.directional_maps, 1):
            selected.append((direction_label(direction), "ADC map", volume(images[0], adc, "ADC map",
                                                                           adc=True, comparison_key=f"adc-{direction}")))
        return replace(restored, summaries=summaries, volumes=tuple(selected), calibration_options=options)

    original = DEFAULT_RAPID_THRESHOLD_FRACTION if rapid else DEFAULT_ADC_THRESHOLD_FRACTION
    archived = _with_snraware(path, run, render(original))

    def refit(percent):
        fraction = percent / 100
        updated = render(fraction, preview=True)
        raw_maps = {view.comparison_key: view.image for _, _, view in updated.volumes if view.adc_map}

        def fit_stage(volumes):
            if not rapid:
                return {"adc": fit_adc(volumes, fraction)}
            maps = analyze_rapid(volumes, directions, b_values, threshold_fraction=fraction).directional_maps
            return {f"adc-{index}": data for index, data in enumerate(maps, 1)}

        comparisons, detail = _refit_comparison_maps(archived.snraware, len(images), raw_maps, fit_stage)
        return replace(updated, snraware=comparisons, detail=detail)

    label = "Mean-reference threshold (%)" if rapid else "Smoothed low-b reference threshold (%)"
    return _offer_threshold(archived, label, original * 100, refit)


def _refit_comparison_maps(archive, source_count, raw_maps, fit):
    comparisons = {key: value for key, value in archive.items() if isinstance(key, int)}
    source = tuple(comparisons.get(index) for index in range(source_count))
    if not comparisons or any(item is None for item in source):
        detail = "Recalculated maps use the acquired series. Stored comparison volumes are incomplete." if archive else ""
        return comparisons, detail

    detail = []

    def stage(attribute, label):
        volumes = tuple(getattr(item, attribute) for item in source)
        if any(volume is None for volume in volumes):
            return {}
        try:
            return fit(volumes)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            detail.append(f"{label} map unavailable at this threshold: {error}")
            return {}

    snraware = stage("image", "SNRAware")
    corrected = stage("q_corrected", "Q-corrected") if snraware else {}
    for key, denoised in snraware.items():
        qc = archive[key].qc if key in archive else ()
        comparisons[key] = SnrawareComparison(denoised, qc, raw=raw_maps[key], q_corrected=corrected.get(key))
    return comparisons, "\n".join(detail)


def _echo_train(run, base, _meta):
    result = read_echo_train_mrd(run)
    if not result.data.size:
        return replace(base, detail="No complete echo-train repetitions are available.")
    return replace(base, summaries=echo_train_views(result), initial_summary=echo_train_initial_summary(result))


def _series_views(result, items):
    return replace(result, volumes=tuple((None, label, view) for label, view in items))


def _spds_views(result, encoding, threshold):
    return spds_result_views(
        result, threshold_fraction=threshold, spectrum_to_rf_sign=encoding.get("spectrum_to_rf_sign"),
    )


def _spafi_views(result, encoding, threshold):
    return spafi_result_views(
        result, threshold_fraction=threshold, spectrum_to_rf_sign=encoding.get("spectrum_to_rf_sign"),
        rf_duration_s=encoding.get("rf_duration_s"), gamma_hz_per_t=encoding.get("gamma_hz_per_t"),
    )


def _spds(run, base, meta):
    result = read_spds_mrd(run)
    if result.delta_b0_t is None or result.gamma_hz_per_t is None:
        return _series_views(base, spds_result_views(result))
    encoding = json.loads(meta["qa.spds.v1"])
    threshold = encoding.get("threshold_fraction")
    archived = _series_views(base, _spds_views(result, encoding, threshold))
    if (type(threshold) not in (int, float) or not 0 <= threshold < 1
            or "spectrum_to_rf_sign" not in encoding):
        return archived

    def refit(percent):
        delay_a, delay_b = result.delays_s
        field = analyze_spds(
            *result.images, delay_a_s=delay_a, delay_b_s=delay_b, gamma_hz_per_t=result.gamma_hz_per_t,
            spectrum_to_rf_sign=encoding["spectrum_to_rf_sign"], threshold_fraction=percent / 100,
        ).delta_b0_t.astype(np.float32)
        return _series_views(base, _spds_views(replace(result, delta_b0_t=field), encoding, percent / 100))

    return _offer_threshold(archived, "Magnitude threshold (%)", threshold * 100, refit)


def _spafi(run, base, meta):
    result = read_spafi_mrd(run)
    if not result.images:
        return replace(base, detail="No SPAFI images are available.")
    if result.b1_t is None:
        return _series_views(base, spafi_result_views(result))
    encoding = json.loads(meta["qa.spds_afi.v1"])
    threshold = encoding.get("threshold_fraction")
    archived = _series_views(base, _spafi_views(result, encoding, threshold))
    if (type(threshold) not in (int, float) or not 0 <= threshold < 1
            or not {"rf_duration_s", "gamma_hz_per_t"} <= encoding.keys()):
        return archived

    def refit(percent):
        field = analyze_spafi(
            *result.images, tr_s=result.tr_s, rf_duration_s=encoding["rf_duration_s"],
            gamma_hz_per_t=encoding["gamma_hz_per_t"], threshold_fraction=percent / 100,
        ).astype(np.float32)
        return _series_views(base, _spafi_views(replace(result, b1_t=field), encoding, percent / 100))

    return _offer_threshold(archived, "Magnitude threshold (%)", threshold * 100, refit)


def _relaxation_measurement(run, base, _meta):
    views = relaxation_measurement_views(read_relaxation_measurement_mrd(run))
    return replace(base, summaries=views, initial_summary=views[0][0])


def _relaxometry(path, run, base):
    result = read_relaxometry_mrd(run)
    base = replace(base, relaxometry=result)
    views = relaxometry_result_views(result)
    if not views:
        return replace(base, detail="No complete relaxometry images are available.")
    archived = _with_snraware(path, run, _series_views(base, views))
    if result.map_s is None:
        return archived

    key = result.sequence_name
    fit = fit_t1_map if key == "t1_map" else fit_t2_map

    def build_map(**parameters):
        def fit_stage(volumes):
            values = fit(volumes, result.times_s, **parameters).astype(np.float32)
            return {key: values}

        raw_maps = fit_stage(result.images)
        updated = _series_views(base, relaxometry_result_views(replace(result, map_s=raw_maps[key])))
        comparisons, detail = _refit_comparison_maps(archived.snraware, len(result.images), raw_maps, fit_stage)
        return replace(updated, snraware=comparisons, detail="\n".join(filter(None, (archived.detail, detail))))

    if result.sequence_name == "t1_map":
        return _offer_threshold(archived, "Longest-TI reference threshold (%)", DEFAULT_T1_THRESHOLD_FRACTION * 100,
                                lambda percent: build_map(threshold_fraction=percent / 100))
    if result.noise_sigma_mv is not None:
        return _offer_threshold(archived, "Echo signal cutoff (× noise σ)", DEFAULT_T2_NOISE_MULTIPLIER,
                                lambda multiplier: build_map(noise_sigma=result.noise_sigma_mv,
                                                             noise_multiplier=multiplier))
    return _offer_threshold(archived, "First-echo reference threshold (%)", DEFAULT_T2_THRESHOLD_FRACTION * 100,
                            lambda percent: build_map(threshold_fraction=percent / 100))


def _spgr(run, base, _meta):
    result = read_spgr_mrd(run)
    if result.analysis is None:
        return replace(base, detail="The SPGR run did not collect all calibration windows.")
    fields = spgr_calibration_fields(result.analysis)
    options = (("Calibration proposal", fields),) if fields else ()
    return replace(base, summaries=spgr_summaries(result.analysis, result.metadata, result.dwell_s),
                   calibration_options=options)


def _pulseq_file(run, base, _meta):
    result = read_pulseq_file_mrd(run)
    return replace(base, window_series=pulseq_window_series(result.plan, result.windows))


_ANALYZERS = {
    **dict.fromkeys(_FREQUENCY, _frequency),
    **dict.fromkeys(_SHIMS, _shimming),
    **dict.fromkeys(_RF, _rabiflops),
    "rabiflops_time": _rabiflops_time,
    "spin_echo_rabiflops_time": _rabiflops_time,
    **dict.fromkeys(_NOISE, _noise),
    "spin_echo_1d": _projection,
    "gradient_efficiency": _gradient_efficiency,
    "rare": _cartesian,
    "dwi": _cartesian,
    "rare_echo_train": _echo_train,
    "dwi_echo_train": _echo_train,
    "dwi_navigator_parity": _echo_train,
    "spds": _spds,
    "spafi": _spafi,
    "spgr": _spgr,
    "pulseq_file": _pulseq_file,
    "t1_measurement": _relaxation_measurement,
    "t2_measurement": _relaxation_measurement,
}


def _with_snraware_view_metadata(run, reports, views):
    """Align archived QC to its source viewer and recover older ROI previews."""
    sequence = run.header.measurement_information.sequence_name
    relaxometry = sequence in _RELAXOMETRY_MAPS
    grouped = relaxometry or sequence in _DIFFUSION_SERIES

    # Derived maps reuse the archived report objects and labels of their source volumes.
    sources = {}
    for key, entries in reports.items():
        if type(key) is not int:
            continue
        for label, report in entries:
            if report.denoising.redeem_measures is None:
                continue
            record = (label, id(report))
            if record not in sources:
                sources[record] = (key, report)
            elif sources[record][0] != key:
                sources[record] = (None, report)

    updates = {}
    for record, (key, report) in sources.items():
        view = views.get(key)
        if key is None or view is None:
            continue
        denoising = report.denoising
        if view.image.shape != (denoising.rms.size, *denoising.residual_middle.shape):
            continue
        weighting = key if grouped else None
        reflections = report.display_reflections_zyx
        try:
            reflections = qc_view_reflections(run, view.image.shape, weighting=weighting)
        except (TypeError, ValueError, ArithmeticError):
            pass  # The dialog can still show the QC in its original coordinates.

        normalization = report.normalization
        roi = (normalization.redeem_background or {}).get("roi")
        if (normalization.background_roi_magnitude is None and (view.kspace is not None or relaxometry)
                and isinstance(roi, dict) and type(roi.get("slice_index")) is int):
            try:
                kspace = reconstruct_relaxometry_source(run, view.image, key).kspace if relaxometry else view.kspace
                plane = background_roi_reference(
                    run, view.image, kspace, roi["slice_index"], weighting=weighting,
                )
            except (TypeError, ValueError, ArithmeticError):
                pass  # The dialog can still show the recorded ROI outline.
            else:
                normalization = replace(normalization, background_roi_magnitude=plane)
        if reflections is not None or normalization is not report.normalization:
            updates[record] = replace(report, normalization=normalization, display_reflections_zyx=reflections)

    if not updates:
        return reports
    return {
        key: tuple((label, updates.get((label, id(report)), report)) for label, report in entries)
        for key, entries in reports.items()
    }


def _with_snraware(path: Path, run: MrdRun, result: HistoryResult) -> HistoryResult:
    try:
        stored = read_snraware_stages(run)
    except ValueError as error:
        detail = f"Stored SNRAware results are unavailable: {error}"
        return replace(result, detail="\n".join(filter(None, (result.detail, detail))))
    if not stored:
        return result

    detail = [result.detail] if result.detail else []
    try:
        qc = read_snraware_qc(path, run.header.measurement_information.measurement_id)
    except (OSError, ValueError) as error:
        qc = {}
        detail.append(f"Stored SNRAware QC is unavailable: {error}")

    views = {view.comparison_key: view for _, _, view in result.volumes if not view.partial}
    if isinstance(result.view, VolumeView) and not result.view.partial:
        views[result.view.comparison_key] = result.view
    qc = _with_snraware_view_metadata(run, qc, views)
    comparisons = {}
    for key, images in stored.items():
        if key not in views or "snraware" not in images:
            continue
        if any(image.shape != views[key].image.shape for image in images.values()):
            continue
        comparisons[key] = SnrawareComparison(
            images["snraware"], qc.get(key, ()), raw=images.get("raw"), q_corrected=images.get("q_corrected"),
        )
    if len(comparisons) < len(stored):
        detail.append("Some stored SNRAware images could not be matched to their raw acquisitions.")
    return replace(result, snraware=comparisons, detail="\n".join(detail))


def _map_products(result):
    products = []
    for _, _, view in result.volumes:
        if not view.adc_map and view.field_map_levels is None:
            continue
        key = view.comparison_key if view.adc_map else "map"
        def item(stage, data):
            return MapProduct(key, stage, data, view.axes, view.fov_m)
        products.append(item("raw", view.image))
        comparison = result.snraware.get(view.comparison_key)
        if comparison is not None:
            if comparison.q_corrected is not None:
                products.append(item("q_corrected", comparison.q_corrected))
            products.append(item("snraware", comparison.image))
    return tuple(products)


def save_history_map(path: Path, preview: HistoryResult, threshold: float) -> None:
    """Save the displayed refit as a new derived version of the same acquisition."""
    spec = preview.map_threshold
    if (preview.status != "completed" or preview.measurement_id is None or spec is None
            or preview.preview_threshold != threshold):
        raise ValueError("Recalculate a completed acquisition before saving a map version.")
    append_map_revision(
        path, expected_measurement_id=preview.measurement_id, sequence_name=preview.sequence_name,
        threshold_label=spec.label, threshold_value=threshold, products=_map_products(preview),
    )


def _saved_diffusion_maps(archived, revision):
    view = archived
    rapid = archived.sequence_name == "rapid"
    if rapid:
        # The RAPID summary plots use the source data at the saved threshold.
        try:
            view = archived.map_threshold.recalculate(revision.threshold_value)
        except (ValueError, RuntimeError, ArithmeticError) as error:
            view = replace(archived, summaries=(), detail=f"RAPID diagnostics unavailable: {error}")
    products = revision.products
    volumes = [(group, label, item) for group, label, item in view.volumes if not item.adc_map]
    reference = volumes[0][2]
    comparisons = {key: comparison for key, comparison in archived.snraware.items() if isinstance(key, int)}
    for (key, stage), data in products.items():
        if stage != "raw":
            continue
        group = direction_label(int(key.removeprefix("adc-"))) if rapid else None
        volume = replace(reference, image=data, kspace=None, sequence_label="ADC map", central_b=None,
                         adc_map=True, comparison_key=key)
        volumes.append((group, "ADC map" if rapid else "ADC Map", volume))
        if (key, "snraware") in products:
            old = archived.snraware.get(key)
            comparisons[key] = SnrawareComparison(
                products[key, "snraware"], old.qc if old is not None else (), raw=data,
                q_corrected=products.get((key, "q_corrected")),
            )
    return replace(view, volumes=tuple(volumes), snraware=comparisons, calibration_options=())


def _saved_map(archived, run, revision):
    name = archived.sequence_name
    if name in _DIFFUSION_SERIES:
        return _saved_diffusion_maps(archived, revision)
    data = revision.products["map", "raw"]
    if name == "spds":
        encoding = json.loads(_metadata(run)["qa.spds.v1"])
        items = _spds_views(replace(read_spds_mrd(run), delta_b0_t=data), encoding, revision.threshold_value / 100)
    elif name == "spafi":
        encoding = json.loads(_metadata(run)["qa.spds_afi.v1"])
        items = _spafi_views(replace(read_spafi_mrd(run), b1_t=data), encoding, revision.threshold_value / 100)
    else:
        items = relaxometry_result_views(replace(read_relaxometry_mrd(run), map_s=data))
        comparisons = {key: value for key, value in archived.snraware.items() if isinstance(key, int)}
        if ("map", "snraware") in revision.products:
            old = archived.snraware.get(name)
            comparisons[name] = SnrawareComparison(
                revision.products["map", "snraware"], old.qc if old is not None else (), raw=data,
                q_corrected=revision.products.get(("map", "q_corrected")),
            )
        return replace(_series_views(archived, items), snraware=comparisons)
    return _series_views(archived, items)


def _with_map_versions(original, run, requested):
    if original.map_threshold is None:
        return original
    try:
        revisions = read_map_revisions(run)
    except ValueError as error:
        if requested not in (None, 0):
            raise
        detail = "\n".join(filter(None, (original.detail, f"Saved versions unavailable: {error}")))
        return replace(original, detail=detail)
    labels = () if not revisions else (
        "Original", *(
            f"Version {index} · {item.threshold_value:g}{'%' if '%' in item.threshold_label else ' × σ'}"
            for index, item in enumerate(revisions, 1)
        ),
    )
    selected = len(revisions) if requested is None else requested
    if not 0 <= selected <= len(revisions):
        raise ValueError("This map version is unavailable.")
    original = replace(original, map_versions=labels)
    if selected == 0:
        return original
    revision = revisions[selected - 1]
    result = _saved_map(original, run, revision)

    def recalculate(value):
        preview = original.map_threshold.recalculate(value)
        return replace(preview, map_threshold=spec, map_versions=labels, map_version=selected,
                       preview_threshold=value, calibration_options=())

    spec = replace(original.map_threshold, original=revision.threshold_value, recalculate=recalculate)
    return replace(result, map_threshold=spec, map_versions=labels, map_version=selected, preview_threshold=None)


def load_history(path: Path, map_version: int | None = None) -> HistoryResult:
    """Build navigation-ready views and proposals without changing the source MRD."""
    run = read_mrd(path)
    info = run.header.measurement_information
    name = (info.sequence_name if info is not None else None) or "Unknown"
    base = HistoryResult(name, run.status, scanner_profile=run.scanner_profile,
                         measurement_id=info.measurement_id if info is not None else None,
                         acquisition_parameters=acquisition_parameters(run.header))
    if not run.acquisitions:
        return replace(base, detail="No complete ADC windows are available.")
    if name in _SIGNALS:
        echo = name.startswith("spin_echo")
        result = replace(base, view=_signal(run.acquisitions, echo=echo, echo_linewidth=echo))
    elif name in _DIFFUSION_SERIES:
        result = _diffusion_series(path, run, base)
    elif name in _RELAXOMETRY_MAPS:
        result = _relaxometry(path, run, base)
    elif name in _ANALYZERS:
        result = _ANALYZERS[name](run, base, _metadata(run))
    else:
        return replace(base, detail=f"{name} has no historical result view.")
    if run.status == "completed" and run.calibration_proposals:
        result = replace(result, calibration_options=_archived_options(run))
    if name in _SNRAWARE:
        result = _with_snraware(path, run, result)
    if not (result.view or result.acquisitions or result.volumes or result.summaries or result.window_series or result.detail):
        result = replace(result, detail="Waiting for a complete acquisition.")
    return _with_map_versions(result, run, map_version)
