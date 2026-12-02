"""Reconstruct historical desktop results from a read-only snapshot of an MRD."""

from dataclasses import dataclass, field, replace
from itertools import groupby
from math import isfinite
from pathlib import Path
import struct

import mrd
import numpy as np

from mrd_io import MrdRun, effective_dwell_s, read_mrd
from mrd_io.workflows.adc_mrd import read_dwi_series_mrd
from mrd_io.workflows.dwi_mrd import read_dwi_encoding_mrd, reconstruct_dwi_mrd
from mrd_io.workflows.echo_train_mrd import read_echo_train_mrd
from mrd_io.workflows.pulseq_file_mrd import read_pulseq_file_mrd
from mrd_io.workflows.rare_mrd import reconstruct_rare_mrd
from mrd_io.workflows.rabiflops_mrd import analyze_rabiflops_mrd
from mrd_io.workflows.shimming_mrd import read_shimming_mrd
from mrd_io.workflows.spin_echo_1d_mrd import analyze_spin_echo_1d_mrd, gradient_phantom_lengths_m
from mrd_io.workflows.spin_echo_rabiflops_mrd import analyze_spin_echo_rabiflops_mrd
from mrd_io.workflows.spds_afi_mrd import read_spds_afi_mrd
from mrd_io.workflows.spds_mrd import read_spds_mrd
from mrd_io.workflows.spgr_mrd import read_spgr_mrd
from sequences.dwi.adc import fit_adc_map
from sequences.dwi.rapid import analyze_rapid, direction_label, directional_adc, fit_relative_gradient
from sequences.fid.fid import analyze_fid
from sequences.fid.find_larmor import analyze_find_larmor
from sequences.fid.rabiflops import _rabi_response
from sequences.fid.shimming import analyze_shimming
from sequences.noise.noise import analyze_noise
from sequences.noise.noise_profile import analyze_noise_profile
from sequences.spin_echo.shimming_se import _analyze_echo_peak
from sequences.spin_echo.spin_echo import analyze_spin_echo
from sequences.spin_echo_1d.gradient_efficiency_1d import _calibration_profile, _measure_profile
from snraware.comparison import SnrawareComparison
from snraware.mrd_storage import read_snraware_stages
from snraware.qc_archive import read_snraware_qc

from .echo_train_workflows import ECHO_TRAIN_INITIAL_SUMMARY, echo_train_views
from .external_workflows import pulseq_window_series
from .measurement_workflows import gradient_axis_summaries, gradient_summary_trace, noise_scan_view, projection_view
from .rapid_figures import rapid_figures
from .spds_afi_workflow import spds_afi_result_views
from .spds_workflow import spds_result_views
from .spgr_workflow import spgr_calibration_fields, spgr_summaries
from .shimming_views import shim_overviews, shim_trial_view
from .workflows import CalibrationField, Curve, ResultView, VolumeView, WindowSeries, _sampling_values, _view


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


_SIGNALS = {"fid", "fid_raw", "spin_echo", "spin_echo_raw"}
_FREQUENCY = {"find_larmor", "spin_echo_find_larmor"}
_SHIMS = {"shimming", "spin_echo_shimming"}
_RF = {"rabiflops", "spin_echo_rabiflops"}
_NOISE = {"noise", "noise_profile"}
_SNRAWARE = {"rare", "dwi", "adc_map", "rapid"}
_CALIBRATION_FIELDS = {
    "larmor_hz": ("Larmor frequency", "Hz"),
    "rf_full_scale_hz": ("RF full scale", "Hz"),
    "gradient_full_scale_t_per_m": ("Gradient full scale (X, Y, Z)", "T/m"),
    "shims_mt_per_m": ("Shim offsets (X, Y, Z)", "mT/m"),
}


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


def _signal(windows, *, echo):
    samples, dwell = _stack(windows)
    analyze = analyze_spin_echo if echo else analyze_fid
    return _view(analyze(samples, dwell_s=dwell), dwell, echo=echo)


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
        curves = (Curve("Receiver noise profile", "Frequency offset (kHz)", "Spectral scatter (µV)",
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
                        comparison_key=0)
    return replace(base, view=volume)


def _diffusion_series(run, base, _meta):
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
        return replace(restored, volumes=tuple(volumes))
    b_values = [image.central_b for image in images]
    data = [image.reconstruction.image for image in images]
    if not rapid:
        ordered = sorted(zip(b_values, data), key=lambda item: item[0])
        b, slices = zip(*ordered)
        adc = fit_adc_map(slices, b)
        volumes.append((None, "ADC Map", volume(images[0], adc.values_mm2_per_s, "ADC map",
                                                adc=True, comparison_key="adc")))
        return replace(restored, volumes=tuple(volumes))
    try:
        result = analyze_rapid(data, directions, b_values)
        correction = fit_relative_gradient(result)
        scales = metadata.get("gradient_full_scale_t_per_m")
        candidates = None
        options = ()
        if scales is not None and len(scales) == 3:
            candidates = tuple(tuple(scale * float(ratio) for scale, ratio in zip(scales, row, strict=True))
                               for row in correction.multipliers)
            options = tuple(
                _calibration("gradient_full_scale_t_per_m", candidate, title=f"Hold {axis} fixed")[0]
                for axis, candidate in zip("XYZ", candidates, strict=True)
                if all(isfinite(item) and item > 0 for item in candidate)
            )
        summaries = rapid_figures(result, images[0].reconstruction.fov_m, axes,
                                  correction=correction, candidate_scales=candidates)
    except (ValueError, RuntimeError, ArithmeticError) as error:
        return replace(restored, detail=f"RAPID diagnostics unavailable: {error}")
    for direction, adc in enumerate(result.directional_maps, 1):
        volumes.append((direction_label(direction), "ADC map", volume(images[0], adc, "ADC map",
                                                                      adc=True, comparison_key=f"adc-{direction}")))
    return replace(restored, summaries=summaries, volumes=tuple(volumes), calibration_options=options)


def _echo_train(run, base, _meta):
    result = read_echo_train_mrd(run)
    if not result.data.size:
        return replace(base, detail="No complete echo-train repetitions are available.")
    return replace(base, summaries=echo_train_views(result), initial_summary=ECHO_TRAIN_INITIAL_SUMMARY)


def _spds(run, base, _meta):
    result = read_spds_mrd(run)
    volumes = tuple((None, label, view) for label, view in spds_result_views(result))
    return replace(base, volumes=volumes)


def _spds_afi(run, base, _meta):
    result = read_spds_afi_mrd(run)
    volumes = tuple((None, label, view) for label, view in spds_afi_result_views(result))
    if not volumes:
        return replace(base, detail="No SPDS AFI images are available.")
    return replace(base, volumes=volumes)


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
    **dict.fromkeys(_NOISE, _noise),
    "spin_echo_1d": _projection,
    "gradient_efficiency": _gradient_efficiency,
    "rare": _cartesian,
    "dwi": _cartesian,
    "rare_echo_train": _echo_train,
    "dwi_echo_train": _echo_train,
    "spds": _spds,
    "spds_afi": _spds_afi,
    "spgr": _spgr,
    "pulseq_file": _pulseq_file,
    "adc_map": _diffusion_series,
    "rapid": _diffusion_series,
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


def load_history(path: Path) -> HistoryResult:
    """Build navigation-ready views and proposals without changing the source MRD."""
    run = read_mrd(path)
    info = run.header.measurement_information
    name = (info.sequence_name if info is not None else None) or "Unknown"
    base = HistoryResult(name, run.status, scanner_profile=run.scanner_profile)
    if not run.acquisitions:
        return replace(base, detail="No complete ADC windows are available.")
    if name in _SIGNALS:
        result = replace(base, view=_signal(run.acquisitions, echo=name.startswith("spin_echo")))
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
    return result
