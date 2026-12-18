"""Build a single preview TR for measurements and calibration trials."""

from functools import partial

import numpy as np
import pypulseq as pp

from scanner.system_settings import ScannerSettings
from sequences.dwi.dwi_echo_train import build_dwi_echo_train
from sequences.dwi.dwi_navigator_parity import build_dwi_navigator_parity
from sequences.fid.fid import build_fid
from sequences.fid.fid_raw import build_fid_raw
from sequences.fid.find_larmor import build_find_larmor
from sequences.fid.rabiflops import build_rabiflops
from sequences.fid.shimming import build_shimming
from sequences.noise.noise import build_noise
from sequences.noise.noise_profile import build_noise_profile
from sequences.rare.rare_echo_train import build_rare_echo_train
from sequences.spin_echo.find_larmor_se import build_find_larmor_se
from sequences.spin_echo.rabiflops_se import _build_calibration
from sequences.spin_echo.shimming_se import build_shimming_se
from sequences.spin_echo.spin_echo import build_spin_echo
from sequences.spin_echo.spin_echo_raw import build_spin_echo_raw
from sequences.spin_echo_1d.gradient_efficiency_1d import build_gradient_efficiency_projection
from sequences.spin_echo_1d.spin_echo_1d import build_spin_echo_1d

from .calibration_workflows import rabiflops_time_plan
from .echo_train_workflows import echo_train_parameters
from .measurement_workflows import _gradient_axes
from .preview_plan import PreviewSelection, SequencePreviewPlan
from .workflows import Values, raw_frequency_parameters


_SCAN_BUILDERS = {
    "fid": (build_fid, ()),
    "fid_raw": (build_fid_raw, ()),
    "find_larmor": (build_find_larmor, ("n_acquisitions",)),
    "shimming": (build_shimming, ("start_from_zero", "start_range_mt_per_m", "end_range_mt_per_m",
                                   "range_factor", "peak_width_hz")),
    "spin_echo": (build_spin_echo, ()),
    "spin_echo_raw": (build_spin_echo_raw, ()),
    "spin_echo_find_larmor": (build_find_larmor_se, ("n_acquisitions",)),
    "spin_echo_shimming": (build_shimming_se, ("start_from_zero", "start_range_mt_per_m",
                                               "end_range_mt_per_m", "range_factor")),
    "spin_echo_1d": (build_spin_echo_1d, ()),
    "noise": (build_noise, ("lna_gain_db",)),
    "noise_profile": (build_noise, ("fit_order",)),
}
_INITIAL_TRS = {"find_larmor", "spin_echo_find_larmor", "shimming", "spin_echo_shimming"}
_ECHO_TRAIN_BUILDERS = {
    "rare_echo_train": build_rare_echo_train,
    "dwi_echo_train": build_dwi_echo_train,
    "dwi_navigator_parity": build_dwi_navigator_parity,
}


def _without_adc(sequence: pp.Sequence) -> pp.Sequence:
    # FID and single spin echo use a delay of the same length for the dummy.
    for index in sequence.block_events:
        block = sequence.get_block(index)
        if block.adc is not None:
            sequence.set_block(index, pp.make_delay(block.block_duration))
            sequence.block_cache.pop(index, None)  # set_block leaves the decoded block cached.
    sequence.set_definition("Scans", 0)
    sequence.set_definition("Dummies", 1)
    return sequence


def _scan_plan(system, values, builder, *, label, count_key="n_scans", dummy_keeps_adc=False, build_full=None):
    choices = (label, "Dummy TR") if values.get("n_dummies", 0) else (label,)
    parameters = {**values, count_key: 1}
    if "n_dummies" in parameters:
        parameters["n_dummies"] = 0

    def build(selection):
        sequence = builder(system=system, **parameters)
        if selection[0] and not dummy_keeps_adc:
            return _without_adc(sequence)
        return sequence

    return SequencePreviewPlan((PreviewSelection("TR", choices),), build, build_full=build_full)


def _rabiflops(system, values, scanner, *, echo):
    if scanner is None:
        raise ValueError("A scanner profile is required for the Rabiflops preview.")
    parameters = values.copy()
    start = parameters.pop("start_percent")
    stop = parameters.pop("end_percent")
    count = parameters.pop("n_amplitudes")
    ratio = parameters.pop("refocusing_ratio") if echo else 1.0
    amplitude_ratio = ratio / 2 if echo and parameters.get("double_refocus_duration") else ratio
    if (not np.all(np.isfinite((start, stop, ratio))) or not 0 < start < stop <= 100
            or ratio <= 0 or stop * amplitude_ratio > 100 or count < 2):
        raise ValueError("Use at least two increasing amplitudes and keep the RF pulses within 0 to 100%.")
    percentages = np.linspace(start, stop, count)
    choices = ("Acquisition TR", "Dummy TR") if parameters["n_dummies"] else ("Acquisition TR",)
    for name in ("integration_width_hz", "phase_width_hz", "exclude_last"):
        parameters.pop(name, None)
    full_parameters = parameters.copy()
    parameters.update(n_scans=1, n_dummies=0)

    def build_full():
        if echo:
            sequence, _ = _build_calibration(
                system=system, rf_full_scale_hz=scanner.rf_full_scale_hz, start_percent=start, end_percent=stop,
                n_amplitudes=count, refocusing_ratio=ratio, **full_parameters,
            )
            return sequence
        return build_rabiflops(
            system=system, amplitudes_hz=percentages / 100 * scanner.rf_full_scale_hz, **full_parameters,
        )

    def build(selection):
        amplitude_index, dummy = selection
        amplitude_hz = float(percentages[amplitude_index]) / 100 * scanner.rf_full_scale_hz
        area_deg = 360 * amplitude_hz * parameters["rf_duration"]
        if echo:
            sequence = build_spin_echo(system=system, flip_exc_deg=area_deg,
                                       flip_ref_deg=area_deg * ratio, **parameters)
        else:
            sequence = build_fid(system=system, flip_angle_deg=area_deg, **parameters)
        return _without_adc(sequence) if dummy else sequence

    return SequencePreviewPlan((
        PreviewSelection("RF amplitude", tuple(f"{value:.8g}%" for value in percentages)),
        PreviewSelection("TR", choices),
    ), build, build_full=build_full)


def preview_rabiflops_time(system, values, scanner=None, *, echo):
    plan = rabiflops_time_plan(system, values, scanner, echo=echo)
    durations = tuple(f"{value * 1e6:.8g} µs" for value in plan.durations_s)
    choices = ("Acquisition TR", "Dummy TR") if plan.n_dummies else ("Acquisition TR",)

    def build(selection):
        point, dummy = selection
        sequence = plan.build_point(point, n_scans=1, n_dummies=0)
        return _without_adc(sequence) if dummy else sequence

    return SequencePreviewPlan((
        PreviewSelection("RF duration", durations),
        PreviewSelection("TR", choices),
    ), build, build_full=plan.build)


def _gradient_efficiency(system, values):
    parameters = values.copy()
    axes = _gradient_axes(parameters.pop("axes"))
    fov = parameters.pop("fov_m")
    for name in ("known_length_m", "n_iterations", "threshold_fraction", "noise_sigma"):
        parameters.pop(name, None)
    parameters["n_scans"] = 1

    def build(selection):
        return build_gradient_efficiency_projection(system=system, axis=axes[selection[0]], fov=fov, **parameters)

    return SequencePreviewPlan((PreviewSelection("Initial projection", tuple(axis.upper() for axis in axes)),), build)


def preview_measurement(system: pp.Opts, values: Values, scanner: ScannerSettings | None = None,
                        *, workflow: str) -> SequencePreviewPlan:
    """Preview a representative repetition or an initial calibration measurement."""
    if workflow in ("rabiflops", "spin_echo_rabiflops"):
        return _rabiflops(system, values, scanner, echo=workflow == "spin_echo_rabiflops")
    if workflow == "gradient_efficiency":
        return _gradient_efficiency(system, values)
    if workflow in _ECHO_TRAIN_BUILDERS:
        builder = _ECHO_TRAIN_BUILDERS[workflow]
        parameters = echo_train_parameters(values)
        return _scan_plan(system, parameters, builder, label="Echo-train TR", count_key="n_repetitions",
                          dummy_keeps_adc=True, build_full=partial(builder, system=system, **parameters))

    builder, excluded = _SCAN_BUILDERS[workflow]
    parameters = {key: value for key, value in values.items() if key not in excluded}
    if workflow in ("fid_raw", "spin_echo_raw"):
        parameters = raw_frequency_parameters(parameters, scanner)
    if workflow in _INITIAL_TRS:
        return _scan_plan(system, parameters, builder, label="Initial acquisition")
    full_builder = build_noise_profile if workflow == "noise_profile" else builder
    return _scan_plan(system, parameters, builder, label="Acquisition TR",
                      build_full=partial(full_builder, system=system, **parameters))
