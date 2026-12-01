"""Translate supported Pulseq RF, gradients and ADC windows to MaRCoS."""

from copy import copy
from dataclasses import dataclass
import logging
from math import isfinite
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from marga_pulseq.interpreter import PSInterpreter
import numpy as np
from pypulseq import Opts, Sequence

from control_system.marcos.receiver import receiver_window
from control_system.marcos.settings import MarcosSettings
from scanner.system_settings import ScannerSettings
from sequences.external.pulseq_file import ExternalPulseqSequence


_INTERPRETER_LOCK = Lock()
_EXTERNAL_LABELS = {"LIN", "PAR", "SLC", "SEG"}
_ZERO_SHIMS = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PulseqEvents:
    rf_windows_us: tuple[tuple[float, float], ...]
    adc_starts_us: tuple[float, ...]
    adc_phase_rad: tuple[float, ...]
    sample_count: int
    dwell_s: float
    frequency_offset_hz: float
    duration_us: float
    raw_rf: bool
    has_gradients: bool
    raw_shims_mt_per_m: tuple[float, float, float] = _ZERO_SHIMS


def pulseq_events(sequence: Sequence, *, system: Opts | None = None) -> PulseqEvents:
    external = isinstance(sequence, ExternalPulseqSequence)
    limits = sequence.system if system is None else system
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Invalid Pulseq timing: {errors}")
    rf_windows, adc_starts, phases, offsets = [], [], [], []
    counts, dwells = [], []
    elapsed = 0
    raster = sequence.block_duration_raster
    rf_reference = sequence.definitions.get("RFReferenceHzPerUnit")
    if rf_reference is not None and rf_reference != 1.0:
        raise ValueError("MaRCoS supports a raw RF reference of 1 Hz per digital unit.")
    raw_rf = rf_reference is not None
    sequence_shims = sequence.definitions.get("ShimOffsets_mT_per_m", _ZERO_SHIMS)
    raw_shims = _ZERO_SHIMS
    if raw_rf and not external and sequence.definitions.get("Name") in ("fid_raw", "spin_echo_raw"):
        raw_shims = _validate_raw_shims(sequence_shims)
    elif np.any(sequence_shims):
        raise ValueError("Set shims in the MaRCoS settings instead of the sequence.")
    has_gradients = False
    for block_id in sequence.block_events:
        block = sequence.get_block(block_id)
        for axis in ("gx", "gy", "gz"):
            gradient = getattr(block, axis)
            if gradient is None:
                continue
            has_gradients = True
            if gradient.type == "trap":
                if min(gradient.rise_time, gradient.fall_time) < sequence.system.grad_raster_time - 1e-12:
                    raise ValueError("Gradient ramp is shorter than the MaRCoS gradient raster.")
            elif not external:
                raise ValueError("MaRCoS supports ordinary trapezoids, not arbitrary gradients.")
            elif gradient.time_id != 0:
                raise ValueError(f"Block {block_id}: MaRCoS requires uniformly sampled gradients.")
            if external:
                _check_gradient_limits(block_id, gradient, sequence.grad_raster_time, limits)
        if external:
            _check_external_extensions(sequence, block_id)
            for label in (block.label or {}).values():
                if label.label not in _EXTERNAL_LABELS:
                    raise ValueError(f"Block {block_id}: Pulseq label {label.label} is not supported.")
        elif getattr(block, "label", None) or getattr(block, "trigger", None):
            raise ValueError("Pulseq labels and triggers are outside the initial MaRCoS FID path.")
        if block.rf is not None:
            rf = block.rf
            _check_offsets(rf)
            if not external and (rf.t.shape != (2,) or rf.signal.shape != (2,)
                                 or not np.allclose(rf.t, (0, rf.shape_dur), rtol=0, atol=1e-12)
                                 or rf.signal[0] != rf.signal[1]):
                raise ValueError("The initial MaRCoS FID path requires a rectangular RF pulse.")
            start = elapsed * raster + rf.delay
            rf_windows.append((start * 1e6, (start + rf.shape_dur) * 1e6))
            offsets.append(rf.freq_offset)
        if block.adc is not None:
            adc = block.adc
            _check_offsets(adc)
            modulation = getattr(adc, "phase_modulation", None)
            if np.size(modulation) > 1 or (external and np.any(modulation)):
                raise ValueError("MaRCoS does not support ADC phase modulation.")
            adc_starts.append((elapsed * raster + adc.delay) * 1e6)
            phases.append(float(adc.phase_offset))
            counts.append(int(adc.num_samples))
            dwells.append(float(adc.dwell))
            offsets.append(adc.freq_offset)
        elapsed += round(block.block_duration / raster)
    if not counts:
        raise ValueError("MaRCoS requires at least one ADC window.")
    if raw_rf and (not rf_windows or has_gradients):
        raise ValueError("MaRCoS raw RF requires RF pulses and a program without sequence gradients.")
    if not external and not rf_windows and has_gradients:
        raise ValueError("MaRCoS ADC-only mode requires a program without gradients.")
    if len(set(counts)) != 1 or not np.allclose(dwells, dwells[0], rtol=0, atol=1e-15):
        raise ValueError("MaRCoS FID requires equal ADC sample counts and requested dwell.")
    if not np.allclose(offsets, offsets[0], rtol=0, atol=1e-9) or not np.all(np.isfinite(phases)):
        raise ValueError("MaRCoS FID requires one common frequency offset and finite ADC phases.")
    return PulseqEvents(
        tuple(rf_windows), tuple(adc_starts), tuple(phases), counts[0], dwells[0],
        float(offsets[0]), elapsed * raster * 1e6, raw_rf, has_gradients, raw_shims,
    )


def _check_offsets(event) -> None:
    if getattr(event, "freq_ppm", 0) or getattr(event, "phase_ppm", 0):
        raise ValueError("Pulseq ppm offsets cannot be represented in the MaRCoS legacy export.")


def _validate_raw_shims(values) -> tuple[float, float, float]:
    offsets = np.asarray(values, dtype=object)
    try:
        valid_shims = offsets.shape == (3,) and all(
            isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
            for value in offsets
        )
    except OverflowError:
        valid_shims = False
    if not valid_shims:
        raise ValueError("Shim offsets must contain three finite real values in XYZ order (mT/m).")
    x, y, z = map(float, offsets)
    return x, y, z


def _check_external_extensions(sequence: Sequence, block_id: int) -> None:
    extension_id = int(sequence.block_events[block_id][6])
    while extension_id:
        kind, _, extension_id = map(int, sequence.extensions_library.data[extension_id])
        name = sequence.get_extension_type_string(kind)
        if name not in ("LABELSET", "LABELINC"):
            raise ValueError(f"Block {block_id}: MaRCoS does not support the Pulseq {name} extension.")


def _check_gradient_limits(block_id, gradient, raster: float, limits: Opts) -> None:
    timing = (gradient.delay,)
    if gradient.type == "trap":
        timing += (gradient.rise_time, gradient.flat_time, gradient.fall_time)
        peak = abs(gradient.amplitude)
        slew = peak / min(gradient.rise_time, gradient.fall_time)
    else:
        waveform = gradient.waveform
        peak = np.max(np.abs(np.r_[gradient.first, waveform, gradient.last]))
        # The legacy interpreter drives the sampled waveform from and back to zero.
        # Compare both the original edges and that transition on the half-raster.
        slew = np.max(np.abs(np.r_[
            2 * (waveform[0] - gradient.first), 2 * waveform[0], np.diff(waveform),
            2 * (gradient.last - waveform[-1]), 2 * waveform[-1],
        ])) / raster
    times_us = np.asarray(timing) * 1e6
    if not np.allclose(times_us, np.rint(times_us), rtol=0, atol=1e-6):
        raise ValueError(f"Block {block_id}: gradient timings must use whole microseconds in the MaRCoS export.")
    if not np.isfinite(peak) or peak > limits.max_grad * (1 + 1e-6):
        raise ValueError(f"Block {block_id}: gradient amplitude exceeds the configured Pulseq limit.")
    if not np.isfinite(slew) or slew > limits.max_slew * (1 + 1e-6):
        raise ValueError(f"Block {block_id}: gradient slew exceeds the configured Pulseq limit.")


def _interpret(sequence: Sequence, settings: MarcosSettings, scanner: ScannerSettings,
               rf_full_scale: float) -> tuple[dict, dict]:
    with TemporaryDirectory(prefix="qa-marcos-") as work:
        folder = Path(work)
        path = folder / "executed.seq"
        external = isinstance(sequence, ExternalPulseqSequence)
        export = sequence
        if external:
            export = copy(sequence)
            # The interpreter treats some custom definitions as hardware options.
            export.definitions = {
                "BlockDurationRaster": sequence.block_duration_raster,
                "GradientRasterTime": sequence.grad_raster_time,
                "RadiofrequencyRasterTime": sequence.rf_raster_time,
            }
        export.write(str(path), v141_compat=True, remove_duplicates=False, create_signature=False)
        # Preserve exact RF amplitude near full scale through the legacy export.
        lines = path.read_text().splitlines(keepends=True)
        section = ""
        for index, line in enumerate(lines):
            if line.startswith("["):
                section = line.strip()
            if external and section == "[EXTENSIONS]":
                lines[index] = ""
            elif external and section == "[BLOCKS]" and line.strip() and not line.startswith(("#", "[")):
                fields = line.split()
                fields[-1] = "0"
                lines[index] = " ".join(fields) + "\n"
            elif section == "[RF]" and line.strip() and not line.startswith(("#", "[")):
                fields = line.split()
                if len(fields) != 8:
                    raise ValueError("Unexpected RF format in the Pulseq 1.4 export.")
                amplitude = sequence.rf_library.data[int(fields[0])][0]
                if abs(amplitude - rf_full_scale) <= 8 * np.spacing(rf_full_scale):
                    amplitude = rf_full_scale
                fields[1] = format(amplitude, ".17g")
                lines[index] = " ".join(fields) + "\n"
        path.write_text("".join(lines))

        # PSInterpreter 0.2.2 modifies the root logger when constructed.
        with _INTERPRETER_LOCK:
            root = logging.getLogger()
            handlers, level = root.handlers.copy(), root.level
            try:
                gx, gy, gz = np.asarray(scanner.gradient_full_scale_t_per_m) * sequence.system.gamma
                interpreter = PSInterpreter(
                    rf_center=scanner.larmor_hz, rf_amp_max=rf_full_scale,
                    gx_max=gx, gy_max=gy, gz_max=gz,
                    clk_t=1 / settings.fpga_clock_mhz, tx_t=sequence.system.rf_raster_time * 1e6,
                    grad_t=sequence.system.grad_raster_time * 1e6, tx_warmup=0,
                    log_file=str(folder / "interpreter"),
                )
            finally:
                for handler in root.handlers.copy():
                    if handler not in handlers:
                        root.removeHandler(handler)
                        handler.close()
                root.setLevel(level)
            interpreter._logger = logging.Logger("qa.marcos.pulseq")
            with open(folder / "qa-interpret.log", "w", encoding="utf-8") as output:
                interpreter._logger.addHandler(logging.StreamHandler(output))
                try:
                    return interpreter.interpret(str(path))
                except (AssertionError, ValueError) as error:
                    output.flush()
                    diagnostics = (folder / "qa-interpret.log").read_text(encoding="utf-8").strip()
                    raise ValueError(f"Pulseq interpretation failed: {error}\n{diagnostics}") from error


def make_waveforms(
    sequence: Sequence, events: PulseqEvents, settings: MarcosSettings,
    scanner: ScannerSettings, raw_dwell_us: float,
) -> dict:
    rf_full_scale = 1.0 if events.raw_rf else scanner.rf_full_scale_hz
    interpreted, metadata = _interpret(sequence, settings, scanner, rf_full_scale)
    if metadata["readout_number"] != len(events.adc_starts_us) * events.sample_count:
        raise ValueError("Interpreter ADC count differs from the Pulseq sequence.")
    rf = np.asarray(events.rf_windows_us, dtype=float).reshape(-1, 2)
    times, values = interpreted["tx_gate"]
    interpreted_rf = np.column_stack((times[values == 1], times[1:][np.diff(values) == -1]))
    if interpreted_rf.shape != rf.shape or not np.allclose(interpreted_rf, rf, rtol=0, atol=1e-6):
        raise ValueError("Interpreter changed the RF gate timing.")

    duration = raw_dwell_us * settings.oversampling * events.sample_count
    rx = np.array([
        receiver_window(start, duration, raw_dwell_us, settings.oversampling,
                        settings.margin_points, settings.cic_delay_points)
        for start in events.adc_starts_us
    ])
    tx = rf.copy()
    tx[:, 0] -= settings.tx_warmup_us
    if np.any(rx[1:, 0] <= rx[:-1, 1]) or np.any(tx[1:, 0] <= tx[:-1, 1]):
        raise ValueError("Padded RX or warmed-up TX windows overlap within their channel.")
    first_possible_tx = np.searchsorted(tx[:, 1], rx[:, 0], side="right")
    valid_indices = first_possible_tx < len(tx)
    if np.any(tx[first_possible_tx[valid_indices], 0] < rx[valid_indices, 1]):
        raise ValueError("A padded RX window overlaps the TX gate.")
    if events.adc_starts_us[-1] + duration > events.duration_us + 1e-6:
        raise ValueError("Quantized useful ADC exceeds the sequence duration.")

    earliest = min(rx[0, 0], tx[0, 0]) if len(tx) else rx[0, 0]
    lead = max(0.0, settings.shim_start_us + settings.shim_settle_us - earliest)
    end = max(events.duration_us, rx[-1, 1]) + lead + settings.end_buffer_us
    times, values = interpreted["tx0"]
    if not len(tx) and np.any(values):
        raise ValueError("ADC-only acquisition must have zero transmit output.")
    waveforms = {
        "tx0": (np.r_[0, times + lead, end], np.r_[0j, values, 0j]),
        "tx_gate": _gate(tx, lead, end),
        "rx0_en": _gate(rx, lead, end),
        "tx1": (np.array([0, end]), np.zeros(2, dtype=complex)),
        "rx1_en": (np.array([0, end]), np.zeros(2)),
    }
    waveforms["rx_gate"] = waveforms["rx0_en"]
    shims_mt_per_m = _ZERO_SHIMS
    if events.raw_rf:
        shims_mt_per_m = events.raw_shims_mt_per_m
    elif len(tx) or events.has_gradients:
        shims_mt_per_m = scanner.shims_mt_per_m
    shim = np.asarray(shims_mt_per_m) * 1e-3 / scanner.gradient_full_scale_t_per_m
    for axis, amplitude in zip("xyz", shim):
        channel = f"grad_v{axis}"
        times, values = interpreted[channel]
        times = times + lead - settings.gradient_delay_us
        if np.any(values[times < 0] != 0):
            raise ValueError("Gradient compensation moves a nonzero gradient before time zero.")
        shim_on = settings.shim_start_us - settings.gradient_delay_us
        shim_off = end - settings.gradient_delay_us
        output_times = np.unique(np.r_[0, times[times >= 0], shim_on, shim_off])
        indices = np.searchsorted(times, output_times, side="right") - 1
        output_values = np.where(indices >= 0, values[np.maximum(indices, 0)], 0)
        output_values += amplitude * ((output_times >= shim_on) & (output_times < shim_off))
        keep = np.r_[True, np.diff(output_values) != 0]
        waveforms[channel] = output_times[keep], output_values[keep]
    for name, (times, values) in waveforms.items():
        ordered, indices = np.unique(times[::-1], return_index=True)
        values = values[::-1][indices]
        if np.any(ordered < 0) or not np.all(np.isfinite(values)) or np.any(np.abs(values) > 1 + 1e-12):
            raise ValueError(f"MaRCoS waveform outside time/amplitude limits: {name}.")
        waveforms[name] = ordered, values
    return waveforms


def _gate(windows: np.ndarray, lead: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    return np.r_[0, (windows + lead).ravel(), end], np.r_[0, np.tile([1, 0], len(windows)), 0]
