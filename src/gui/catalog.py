"""List the programmed workflows and the current MaRCoS launch capabilities."""

from dataclasses import replace
from functools import partial
from inspect import signature

from pypulseq import Opts

from mrd_io.workflows.rabiflops_mrd import run_rabiflops_mrd
from sequences.dwi.adc import ADC_DEFAULT_PHASE2, DEFAULT_AMPLITUDES_MTM
from sequences.dwi.rapid import DEFAULT_AMPLITUDES_MTM as RAPID_AMPLITUDES, DEFAULTS as RAPID_DEFAULTS
from sequences.dwi.rapid import DIRECTIONS as RAPID_DIRECTIONS
from sequences.dwi.diffusion_b import preparation_b_value
from sequences.dwi.dwi import (
    DWI_NAVIGATOR_IMAGING_ETL, build_dwi, build_dwi_navigator, plan_dwi_navigator_trs,
)
from sequences.dwi.dwi_echo_train import build_dwi_echo_train
from sequences.dwi.dwi_navigator_parity import build_dwi_navigator_parity
from sequences.fid.fid import build_fid
from sequences.fid.fid_raw import build_fid_raw
from sequences.fid.find_larmor import build_find_larmor, run_find_larmor
from sequences.fid.shimming import build_shimming, run_shimming
from sequences.noise.noise import DEFAULT_LNA_GAIN_DB, build_noise
from sequences.noise.noise_profile import build_noise_profile
from sequences.rabiflops_time import plan_rabiflops_time
from sequences.rare.rare import build_rare
from sequences.rare.rare_echo_train import build_rare_echo_train
from sequences.relaxometry.mese import build_mese
from sequences.relaxometry.t1_map import DEFAULT_INVERSION_TIMES_S, DEFAULT_T1_TR_S
from sequences.relaxometry.t1_measurement import plan_t1_measurement
from sequences.relaxometry.t2_measurement import build_t2_measurement
from sequences.spds.spds import build_spds
from sequences.spds.spafi import build_spafi
from sequences.spgr.spgr import build_spgr
from sequences.spin_echo.shimming_se import build_shimming_se, run_shimming_se
from sequences.spin_echo.spin_echo import build_spin_echo
from sequences.spin_echo.spin_echo_raw import build_spin_echo_raw
from sequences.spin_echo_1d.gradient_efficiency_1d import (
    build_gradient_efficiency_projection, run_gradient_efficiency_calibration,
)
from sequences.spin_echo_1d.spin_echo_1d import build_spin_echo_1d

from .calibration_workflows import run_rabiflops, run_rabiflops_time, run_shims, shim_trials
from .cartesian_workflows import cartesian_duration, preview_dwi, preview_rare, run_adc_map, run_dwi, run_rare
from .composite_preview import preview_adc_map, preview_external_file, preview_external_folder, preview_rapid
from .echo_train_workflows import echo_train_duration, run_echo_train
from .external_workflows import external_scan_count, run_external_file
from .mapping_preview import preview_spds, preview_spgr
from .measurement_preview import preview_measurement, preview_rabiflops_time
from .rapid_workflow import run_rapid
from .relaxation_measurement_workflows import (
    preview_t1_measurement, preview_t2_measurement, run_relaxation_measurement, t1_measurement_duration,
)
from .relaxometry_workflows import (
    preview_t1_map, preview_t2_map, run_t1_map, run_t2_map, t1_acquisition_count, t1_duration, t2_duration,
)
from .spafi_workflow import preview_spafi, run_spafi, spafi_duration
from .spds_workflow import run_spds, spds_duration, spds_sampling
from .spgr_workflow import run_spgr, spgr_duration
from .measurement_workflows import gradient_trial_count, run_gradient_efficiency, run_projection, run_receiver_noise
from .workflows import (
    Parameter, Workflow, _duration, _fid_parameters, _run_calibration, _run_single, _sampling, run_raw_signal,
)


_PROTON_GAMMA = Opts().gamma


_UNITS = {
    "amplitudes_mtm": ("Diffusion amplitudes (mT/m)", 1),
    "tr": ("TR (ms)", 1e-3),
    "te": ("TE (ms)", 1e-3),
    "te_1": ("TE1 (ms)", 1e-3),
    "te_2": ("TE2 (ms)", 1e-3),
    "tr_1": ("Short TR (ms)", 1e-3),
    "tr_2": ("Long TR (ms)", 1e-3),
    "tr_2_factor": ("Long / short TR", 1),
    "prephasing_time": ("Prephasing time (ms)", 1e-3),
    "rewinding_time": ("Rewinding time (ms)", 1e-3),
    "spoiling_time": ("Spoiling time (ms)", 1e-3),
    "spoiler_extent": ("Spoiler extent (cm, XYZ)", 1e-2),
    "spoiler_duration_s": ("Spoiler duration (ms)", 1e-3),
    "prep_te": ("Preparation TE (ms)", 1e-3),
    "rf_duration": ("RF duration (µs)", 1e-6),
    "rf_ref_duration_s": ("Refocusing duration (µs)", 1e-6),
    "double_refocus_duration": ("Double refocus duration", 1),
    "acq_delay": ("Acquisition delay (ms)", 1e-3),
    "dwell": ("Dwell (µs)", 1e-6),
    "delay_a_s": ("RF to sample A (µs)", 1e-6),
    "delay_b_s": ("RF to sample B (µs)", 1e-6),
    "delay_s": ("RF to sample (µs)", 1e-6),
    "plateau_guard_s": ("Gradient settling time (µs)", 1e-6),
    "n_x": ("X points", 1),
    "n_y": ("Y points", 1),
    "n_z": ("Z points", 1),
    "freq_offset": ("Frequency offset (Hz)", 1),
    "fov": ("FOV (cm)", 1e-2),
    "fov_read": ("Readout FOV (cm)", 1e-2),
    "fov_m": ("FOV (cm)", 1e-2),
    "known_length_m": ("Phantom length (cm, XYZ)", 1e-2),
    "echo_spacing": ("Echo spacing (ms)", 1e-3),
    "inversion_time": ("Inversion time (ms)", 1e-3),
    "inversion_times_s": ("Inversion times (ms)", 1e-3),
    "recovery_delay_s": ("Recovery delay (ms)", 1e-3),
    "inversion_spoiler_flattop": ("Inversion spoiler flat-top (ms)", 1e-3),
    "grad_ramp_time": ("Gradient ramp time (µs)", 1e-6),
    "readout_correction_s": ("Readout timing correction (µs)", 1e-6),
    "pe_flattop": ("Phase encoding flat-top (µs)", 1e-6),
    "diff_flat_time": ("Diff. flat time (ms)", 1e-3),
    "diff_ramp_time": ("Diff. ramp time (ms)", 1e-3),
    "diff_delta": ("Diff. grad. separation (ms)", 1e-3),
    "diff_grad_amplitude": ("Diff. grad. amp. (mT/m)", 1),
    "n_readout": ("Readout samples", 1),
    "n_scans": ("Scans", 1),
    "n_dummies": ("Dummy scans", 1),
    "n_noise": ("Noise windows", 1),
    "n_amplitudes": ("Amplitudes", 1),
    "n_points": ("Number of points", 1),
    "amplitude_percent": ("Fixed RF amplitude (%)", 1),
    "start_duration_s": ("Start duration (µs)", 1e-6),
    "end_duration_s": ("End duration (µs)", 1e-6),
    "custom_mask": ("Custom phase mask (JSON array)", 1),
    "start_percent": ("Start amplitude (%)", 1),
    "end_percent": ("End amplitude (%)", 1),
    "start_range_mt_per_m": ("Start range (mT/m)", 1),
    "end_range_mt_per_m": ("End range (mT/m)", 1),
    "shims_mt_per_m": ("Shim offsets (mT/m, XYZ)", 1),
    "rf_amplitude_percent": ("RF (% digital full scale)", 1),
    "rf_exc_percent": ("Excitation RF (% digital full scale)", 1),
    "rf_ref_percent": ("Refocusing RF (% digital full scale)", 1),
    "lna_gain_db": ("LNA gain (dB)", 1),
}
_MINIMUM = {"n_dummies": 0, "n_noise": 0, "exclude_last": 0, "n_amplitudes": 2, "fit_order": 0,
            "inversion_spoiler_flattop": 0, "n_points": 2}
_POSITIVE = {"tr", "te", "dwell", "rf_duration", "rf_ref_duration_s", "refocusing_ratio",
             "integration_width_hz", "phase_width_hz",
             "start_percent", "end_percent", "amplitude_percent", "start_duration_s", "end_duration_s",
             "known_length_m", "spoiler_cycles", "spoiler_duration_s"}


def _field(key, default):
    if key in _UNITS:
        label, scale = _UNITS[key]
    else:
        name, sep, unit = key.rpartition("_")
        units = {"hz": "Hz", "deg": "°", "percent": "%"}
        label = f"{name.replace('_', ' ').capitalize()} ({units[unit]})" if sep and unit in units else key.replace("_", " ").capitalize()
        scale = 1
    integer = type(default) is int
    if isinstance(default, tuple):
        kind = "text" if isinstance(default[0], str) else "tuple"
        if kind == "text":
            default = ", ".join(default)
    elif type(default) is bool:
        kind = "bool"
    elif key == "custom_mask":
        kind = "optional_text"
    elif isinstance(default, str):
        kind = "text"
    elif key == "known_length_m":
        kind = "number_or_tuple"
    elif default is None or key == "inversion_spoiler_flattop":
        kind = "optional"
    else:
        kind = "number"
    return Parameter(key, label, scale=scale, minimum=_MINIMUM.get(key, 1 if integer else None),
                     integer=integer, default=default, positive=key in _POSITIVE, kind=kind)


def _fields(*builders, include=None, omit=(), overrides=None):
    defaults = {}
    for builder in builders:
        for key, parameter in signature(builder).parameters.items():
            if parameter.default is not parameter.empty:
                defaults[key] = parameter.default
    defaults.update(overrides or {})
    return tuple(_field(key, default) for key, default in defaults.items()
                 if key not in omit and (include is None or key in include))


def _raw_fields(builder, **options):
    frequency = Parameter("larmor_hz", "Larmor frequency (MHz)", scale=1e6, positive=True, kind="optional")
    return (frequency,) + tuple(field for field in _fields(builder, **options) if field.key != "freq_offset")


_ECHO = _fields(build_spin_echo)
_ECHO_RAW = tuple(
    replace(field, label="Excitation duration (µs)") if field.key == "rf_duration" else field
    for field in _raw_fields(build_spin_echo_raw, overrides={"rf_ref_duration_s": 800e-6})
)
_COUNT = Parameter("n_acquisitions", "Acquisitions", minimum=2, integer=True,
                   default=signature(run_find_larmor).parameters["n_acquisitions"].default)
_SEARCH_NAMES = ("start_range_mt_per_m", "end_range_mt_per_m", "range_factor")
_SHIM_START = (Parameter("start_from_zero", "Start shimming from zero", default=False, kind="bool"),)
_FID_SHIM = _SHIM_START + _fields(build_shimming) + _fields(run_shimming, include=(*_SEARCH_NAMES, "peak_width_hz"))
_ECHO_PHASES = ("tx_exc_phase_deg", "tx_ref_phase_deg")
_ECHO_SHIM = (_SHIM_START + _fields(build_spin_echo, build_shimming_se, omit=(*_ECHO_PHASES, "n_dummies"))
              + _fields(run_shimming_se, include=_SEARCH_NAMES))
_RF_AMPLITUDES = (_field("start_percent", 4.0), _field("end_percent", 15.0), _field("n_amplitudes", 10))
_FID_RF = _RF_AMPLITUDES + _fields(run_rabiflops_mrd, omit=("on_window",))
_ECHO_RF = _RF_AMPLITUDES + _fields(build_spin_echo, omit=(*_ECHO_PHASES, "flip_exc_deg", "flip_ref_deg"),
                                   overrides={"refocusing_ratio": 2.0})
_RF_TIMES = _fields(
    plan_rabiflops_time, include=("amplitude_percent", "start_duration_s", "end_duration_s", "n_points"),
)
_FID_RF_TIME = _RF_TIMES + _fields(run_rabiflops_mrd, omit=("on_window", "rf_duration"))
_ECHO_RF_TIME = (
    _RF_TIMES + _fields(build_spin_echo, omit=(*_ECHO_PHASES, "flip_exc_deg", "flip_ref_deg", "rf_duration"))
    + _fields(plan_rabiflops_time, include=("refocusing_ratio",))
)


def _frequency_duration(values):
    return _duration(values) * _frequency_acquisitions(values)


def _frequency_acquisitions(values):
    return values["n_acquisitions"]


def _adc_acquisitions(values):
    return len(values["amplitudes_mtm"])


def _rapid_acquisitions(values):
    return len(RAPID_DIRECTIONS) * len(values["amplitudes_mtm"]) + 2


def _sweep_duration(values):
    return _duration(values) * values["n_amplitudes"]


def _time_sweep_duration(values):
    return _duration(values) * values["n_points"]


def _shim_duration(values):
    return _duration({"n_dummies": 0} | values) * shim_trials(values)


def _scans_duration(values):
    return values["tr"] * values["n_scans"]


def _cartesian_fields(builder, *per_echo, **field_options):
    labels = {
        "fov": "FOV (cm, readout, ph1, ph2)",
        "axes": "Axes (readout, ph1, ph2)",
        "partial_fourier": "Partial Fourier (ph1, ph2)",
    }
    return tuple(
        replace(field, label=labels.get(field.key, field.label),
                kind="number_or_tuple" if field.key in per_echo else field.kind)
        for field in _fields(builder, **field_options)
    )


def _echo_train_fields(builder):
    labels = {
        "etl": "Echoes per train",
        "n_repetitions": "Repetitions",
        "n_dummies": "Dummy repetitions",
        "center_samples": "Samples in centre mean",
        "fov": "FOV (cm, readout, ph1, ph2)",
        "axes": "Axes (readout, ph1, ph2)",
        "image_phase_steps": "Image phase steps (ph1, ph2 JSON, optional)",
        "swap_navigator_pairs": "Swap ph1 and ph2 navigator pairs",
    }
    kinds = {"flip_ref_deg": "number_or_tuple", "rf_ref_phase_deg": "number_or_tuple",
             "image_phase_steps": "optional_text"}
    overrides = {"center_samples": 5}
    if builder is build_dwi_navigator_parity:
        overrides["image_phase_steps"] = None
    return tuple(replace(field, label=labels.get(field.key, field.label), kind=kinds.get(field.key, field.kind))
                 for field in _fields(builder, overrides=overrides))


def _nominal_diffusion_b(values):
    amplitudes = values.get("amplitudes_mtm")
    if amplitudes is None:
        amplitudes = (values["diff_grad_amplitude"],)
    return tuple(preparation_b_value(amplitude, values["diff_flat_time"], values["diff_ramp_time"],
                                     values["diff_delta"], _PROTON_GAMMA)
                 for amplitude in amplitudes)


def _gradient_efficiency_duration(values):
    return _scans_duration(values) * gradient_trial_count(values)


EXTERNAL_FILE = Workflow(
    "Pulseq file", "External",
    (
        Parameter("seq_file", "Pulseq file", kind="seq_file"),
        Parameter("n_scans", "Scans", minimum=1, integer=True, default=1),
    ),
    run=run_external_file, acquisition_count=external_scan_count, preset_id="external_pulseq_file",
    preview=preview_external_file,
)
EXTERNAL_FOLDER = Workflow(
    "Pulseq folder", "External", (Parameter("seq_folder", "Pulseq folder", kind="directory"),),
    preset_id="external_pulseq_folder", preview=preview_external_folder,
)


_DWI_ECHO_TRAIN = Workflow(
    "DWI echo train", "DWI", _echo_train_fields(build_dwi_echo_train), echo_train_duration,
    partial(run_echo_train, builder=build_dwi_echo_train), _sampling, nominal_b=_nominal_diffusion_b,
    preset_id="dwi_echo_train", preview=partial(preview_measurement, workflow="dwi_echo_train"),
)


WORKFLOWS = (
    Workflow("FID", "FID", _fid_parameters(build_fid), _duration, _run_single, _sampling, preset_id="fid",
             preview=partial(preview_measurement, workflow="fid")),
    Workflow("Find Larmor", "FID", _fid_parameters(build_find_larmor, calibration=True) + (_COUNT,),
             _frequency_duration, _run_calibration, _sampling, calibration=True, requires_spectrum_sign=True,
             indexed_results=True, acquisition_count=_frequency_acquisitions, preset_id="find_larmor",
             preview=partial(preview_measurement, workflow="find_larmor")),
    Workflow("Shimming", "FID", _FID_SHIM, _shim_duration, partial(run_shims, builder=build_shimming, echo=False),
             _sampling, calibration=True, adjusts_shims=True, indexed_results=True, acquisition_count=shim_trials,
             preset_id="shimming", preview=partial(preview_measurement, workflow="shimming")),
    Workflow("Rabiflops sweep amplitude", "FID", _FID_RF, _sweep_duration, partial(run_rabiflops, echo=False),
             _sampling, calibration=True, indexed_results=True, preference_name="Rabiflops", preset_id="rabiflops",
             preview=partial(preview_measurement, workflow="rabiflops"), preview_needs_scanner=True),
    Workflow("Rabiflops sweep time", "FID", _FID_RF_TIME, _time_sweep_duration, partial(run_rabiflops_time, echo=False),
             _sampling, calibration=True, indexed_results=True, preset_id="rabiflops_time",
             preview=partial(preview_rabiflops_time, echo=False), preview_needs_scanner=True),
    Workflow("Raw FID", "FID", _raw_fields(build_fid_raw), _duration, partial(run_raw_signal, builder=build_fid_raw),
             _sampling, preset_id="fid_raw", preview=partial(preview_measurement, workflow="fid_raw"),
             preview_needs_scanner=True),
    Workflow("Spin echo", "Spin Echo", _ECHO, _duration, partial(_run_single, builder=build_spin_echo, echo=True),
             _sampling, preset_id="spin_echo", preview=partial(preview_measurement, workflow="spin_echo")),
    Workflow("Find Larmor", "Spin Echo", _fields(build_spin_echo, omit=("freq_offset",)) + (_COUNT,),
             _frequency_duration, partial(_run_calibration, echo=True), _sampling,
             calibration=True, requires_spectrum_sign=True, indexed_results=True, acquisition_count=_frequency_acquisitions,
             preference_name="Find Larmor (spin echo)", preset_id="spin_echo_find_larmor",
             preview=partial(preview_measurement, workflow="spin_echo_find_larmor")),
    Workflow("Shimming", "Spin Echo", _ECHO_SHIM, _shim_duration,
             partial(run_shims, builder=build_shimming_se, echo=True), _sampling,
             calibration=True, adjusts_shims=True, indexed_results=True, acquisition_count=shim_trials,
             preference_name="Shimming (spin echo)", preset_id="spin_echo_shimming",
             preview=partial(preview_measurement, workflow="spin_echo_shimming")),
    Workflow("Rabiflops sweep amplitude", "Spin Echo", _ECHO_RF, _sweep_duration,
             partial(run_rabiflops, echo=True), _sampling, calibration=True, indexed_results=True,
             preference_name="Rabiflops (spin echo)", preset_id="spin_echo_rabiflops",
             preview=partial(preview_measurement, workflow="spin_echo_rabiflops"), preview_needs_scanner=True),
    Workflow("Rabiflops sweep time", "Spin Echo", _ECHO_RF_TIME, _time_sweep_duration,
             partial(run_rabiflops_time, echo=True), _sampling, calibration=True, indexed_results=True,
             preset_id="spin_echo_rabiflops_time", preview=partial(preview_rabiflops_time, echo=True),
             preview_needs_scanner=True),
    Workflow("Raw spin echo", "Spin Echo", _ECHO_RAW,
             _duration, partial(run_raw_signal, builder=build_spin_echo_raw, echo=True), _sampling,
             preset_id="spin_echo_raw", preview=partial(preview_measurement, workflow="spin_echo_raw"),
             preview_needs_scanner=True),
    Workflow("Spin echo projection", "Spin Echo 1D", _fields(build_spin_echo_1d), _scans_duration,
             run_projection, _sampling, preset_id="spin_echo_1d",
             preview=partial(preview_measurement, workflow="spin_echo_1d")),
    Workflow("Gradient efficiency", "Spin Echo 1D",
             tuple(replace(field, label="Axes (comma-separated X, Y, Z)") if field.key == "axes" else field
                   for field in _fields(build_spin_echo_1d, build_gradient_efficiency_projection,
                                        run_gradient_efficiency_calibration, omit=("axis", "fov", "on_measurement"),
                                        overrides={"known_length_m": None})),
             _gradient_efficiency_duration, run_gradient_efficiency, _sampling, calibration=True,
             indexed_results=True, acquisition_count=gradient_trial_count, preset_id="gradient_efficiency",
             preview=partial(preview_measurement, workflow="gradient_efficiency")),
    Workflow("RARE", "RARE", _cartesian_fields(build_rare, "flip_ref_deg"), cartesian_duration, run_rare, _sampling,
             snraware_default=True, preset_id="rare", preview=preview_rare),
    Workflow("RARE echo train", "RARE", _echo_train_fields(build_rare_echo_train), echo_train_duration,
             partial(run_echo_train, builder=build_rare_echo_train), _sampling, preset_id="rare_echo_train",
             preview=partial(preview_measurement, workflow="rare_echo_train")),
    Workflow("DWI", "DWI", _cartesian_fields(build_dwi, "flip_ref_deg", "rf_ref_phase_deg"),
             cartesian_duration, run_dwi, _sampling, nominal_b=_nominal_diffusion_b, snraware_default=True,
             preset_id="dwi", preview=preview_dwi),
    _DWI_ECHO_TRAIN,
    Workflow("ADC Map", "DWI",
             (_field("amplitudes_mtm", DEFAULT_AMPLITUDES_MTM),) + _cartesian_fields(
                 build_dwi, "flip_ref_deg", "rf_ref_phase_deg",
                 omit=("diff_grad_amplitude",), overrides={"n_ph2": ADC_DEFAULT_PHASE2},
             ),
             lambda values: cartesian_duration(values) * _adc_acquisitions(values),
             run_adc_map, _sampling, indexed_results=True, nominal_b=_nominal_diffusion_b,
             acquisition_count=_adc_acquisitions, snraware_default=True, preset_id="adc_map",
             preview=preview_adc_map),
    Workflow("RAPID", "DWI",
             (_field("amplitudes_mtm", RAPID_AMPLITUDES),) + _cartesian_fields(
                 build_dwi, "flip_ref_deg", "rf_ref_phase_deg",
                 omit=("diff_grad_amplitude", "diff_direction"), overrides=RAPID_DEFAULTS,
             ),
             lambda values: cartesian_duration(values) * _rapid_acquisitions(values),
             run_rapid, _sampling, indexed_results=True, nominal_b=_nominal_diffusion_b,
             acquisition_count=_rapid_acquisitions, calibration=True, qa=True, snraware_default=False, preset_id="rapid",
             preview=preview_rapid),
    Workflow("DWI navigator parity test", "DWI Navigators", _echo_train_fields(build_dwi_navigator_parity),
             echo_train_duration, partial(run_echo_train, builder=build_dwi_navigator_parity), _sampling,
             nominal_b=_nominal_diffusion_b, preset_id="dwi_navigator_parity",
             preview=partial(preview_measurement, workflow="dwi_navigator_parity")),
    Workflow("DWI navigators", "DWI Navigators",
             (Parameter("navigators", "Enable navigator block", default=True, kind="bool"),)
             + _cartesian_fields(build_dwi, "flip_ref_deg", "rf_ref_phase_deg", omit=("etl",)),
             lambda values: cartesian_duration({**values, "etl": DWI_NAVIGATOR_IMAGING_ETL}),
             partial(run_dwi, builder=build_dwi_navigator), _sampling, nominal_b=_nominal_diffusion_b,
             snraware_default=True, preset_id="dwi_navigator_image",
             preview=partial(preview_dwi, planner=plan_dwi_navigator_trs, builder=build_dwi_navigator)),
    Workflow("T₁ Map", "Relaxometry",
             (_field("inversion_times_s", DEFAULT_INVERSION_TIMES_S),
              replace(_field("inversion_spoiler_flattop", 10e-3), label="Spoiler flat-top (ms)")) + _cartesian_fields(
                  build_rare, "flip_ref_deg", omit=("inversion_time", "inversion_spoiler_flattop"),
                  overrides={"tr": DEFAULT_T1_TR_S, "n_readout": 96, "n_ph1": 64, "etl": 8},
              ), t1_duration, run_t1_map, _sampling, indexed_results=True,
             acquisition_count=t1_acquisition_count, snraware_default=True, preset_id="t1_map", preview=preview_t1_map),
    Workflow("T₂ Map", "Relaxometry",
             tuple(replace(field, label="Echoes per train", minimum=3) if field.key == "etl" else field
                   for field in _cartesian_fields(build_mese)),
             t2_duration, run_t2_map, _sampling, indexed_results=True, acquisition_count=lambda values: 1,
             snraware_default=True, preset_id="t2_map", preview=preview_t2_map),
    Workflow("T₁ Measurement", "Relaxometry",
             _fields(plan_t1_measurement) + (Parameter("center_samples", "Samples in centre mean", minimum=1,
                                                       integer=True, default=5),),
             t1_measurement_duration, partial(run_relaxation_measurement, name="t1_measurement"), _sampling,
             preset_id="t1_measurement", preview=preview_t1_measurement),
    Workflow("T₂ Measurement", "Relaxometry",
             _echo_train_fields(build_t2_measurement) + (
                 Parameter("first_echo", "First fit echo", minimum=1, integer=True, default=1),
                 Parameter("last_echo", "Last fit echo", minimum=1, integer=True, kind="optional"),
             ),
             echo_train_duration, partial(run_relaxation_measurement, name="t2_measurement"), _sampling,
             preset_id="t2_measurement", preview=preview_t2_measurement),
    Workflow("SPDS B₀ map", "Maps",
             tuple(replace(field, label="FOV X, Y, Z (cm)") if field.key == "fov_m" else field
                   for field in _fields(build_spds)) + (
                 Parameter("threshold_fraction", "Magnitude threshold (%)", scale=.01, default=.10, minimum=0),
             ), spds_duration, run_spds, spds_sampling, requires_spectrum_sign=True,
             indexed_results=True, acquisition_count=lambda values: 2, preset_id="spds", preview=preview_spds),
    Workflow("SPAFI B₁ map", "Maps",
             tuple(replace(field, label="FOV X, Y, Z (cm)") if field.key == "fov_m"
                   else replace(field, label="Dummy pairs") if field.key == "n_dummies"
                   else field for field in _fields(build_spafi)) + (
                 Parameter("threshold_fraction", "Magnitude threshold (%)", scale=.01, default=.10, minimum=0),
             ), spafi_duration, run_spafi, spds_sampling, requires_spectrum_sign=True,
             indexed_results=True, acquisition_count=lambda values: 1, preset_id="spafi",
             preview=preview_spafi, preference_name="SPDS B₁ map"),
    Workflow("spgr", "Fast calibration",
             _fields(build_spgr, omit=("projection_axes",)) + (
                 Parameter("discard_repetitions", "Discard initial repetitions", minimum=0, integer=True, default=8),
                 Parameter("snr_threshold", "SNR threshold", positive=True, default=2.0),
             ), spgr_duration, run_spgr, _sampling, calibration=True, requires_spectrum_sign=True, preset_id="spgr",
             preview=preview_spgr),
    Workflow("Noise", "Noise", _fields(build_noise, overrides={"lna_gain_db": DEFAULT_LNA_GAIN_DB}),
             _scans_duration, run_receiver_noise, _sampling, indexed_results=True, preset_id="noise",
             preview=partial(preview_measurement, workflow="noise")),
    Workflow("Noise Profile", "Noise", _fields(build_noise_profile, overrides={"fit_order": 15}),
             _scans_duration, partial(run_receiver_noise, profile=True), _sampling, preset_id="noise_profile",
             preview=partial(preview_measurement, workflow="noise_profile")),
    EXTERNAL_FILE,
    EXTERNAL_FOLDER,
)

PRESET_WORKFLOWS = {workflow.preset_id: workflow for workflow in WORKFLOWS}
# Resolve saved presets and MRD inputs from the former duplicate catalog entry.
PRESET_WORKFLOWS["dwi_echo_train_navigators"] = _DWI_ECHO_TRAIN

SAVED_PRESET_WORKFLOWS = PRESET_WORKFLOWS | {"spds_afi": PRESET_WORKFLOWS["spafi"]}
