"""Build the same-polarity spoiled gradient-echo calibration sequence."""

from collections.abc import Callable
from dataclasses import dataclass
from inspect import signature
from typing import Any, Literal

import numpy as np
import pypulseq as pp


SpgrTrKind = Literal["short", "long", "dummy"]


@dataclass(frozen=True)
class SpgrTrPlan:
    """Keep the per-axis event timings and emit one selected TR on demand."""

    projection_axes: tuple[str, ...]
    n_dummies: int
    n_repetitions: int
    _system: pp.Opts
    _append_tr: Callable[[pp.Sequence, SpgrTrKind, int], None]
    _definitions: dict[str, Any]

    def build_tr(self, kind: SpgrTrKind, axis_index: int = 0) -> pp.Sequence:
        """Return one short, long or RF-only TR for the selected projection."""
        if kind not in ("short", "long", "dummy") or (kind == "dummy" and not self.n_dummies):
            raise ValueError("The selected SPGR TR is unavailable.")
        if (not isinstance(axis_index, (int, np.integer)) or isinstance(axis_index, (bool, np.bool_))
                or not 0 <= axis_index < len(self.projection_axes)):
            raise ValueError("SPGR projection axis is outside the selected range.")
        sequence = pp.Sequence(self._system)
        self._append_tr(sequence, kind, axis_index)
        _check_timing(sequence)
        return sequence

    def _assemble(self) -> pp.Sequence:
        sequence = pp.Sequence(self._system)
        for _ in range(self.n_dummies):
            self._append_tr(sequence, "dummy", 0)
        for axis_index in range(len(self.projection_axes)):
            for _ in range(self.n_repetitions):
                self._append_tr(sequence, "short", axis_index)
                self._append_tr(sequence, "long", axis_index)
        for name, value in self._definitions.items():
            sequence.set_definition(name, value)
        _check_timing(sequence)
        return sequence


def _check_timing(sequence):
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Pulseq timing check failed; TE/TR must fit the hardware rasters: {errors}")


def plan_spgr_trs(
    *,
    system: pp.Opts,
    fov: float = 220e-3,
    n_readout: int = 40,
    n_dummies: int = 10,
    n_repetitions: int = 11,
    projection_axes: tuple[str, ...] = ("x", "y", "z"),
    flip_angle_deg: float = 60.0,
    rf_duration: float = 800e-6,
    te_1: float = 6e-3,
    te_2: float = 9e-3,
    tr_1: float = 20e-3,
    tr_2_factor: float = 5.0,
    dwell: float = 25e-6,
    prephasing_time: float = 1e-3,
    rewinding_time: float = 1e-3,
    spoiling_time: float = 2e-3,
    spoiler_cycles: float = 160.0,
    spoiler_extent: tuple[float, float, float] = (220e-3, 220e-3, 220e-3),
    freq_offset: float = 0.0,
) -> SpgrTrPlan:
    """Plan short-TR TE1, long-TR TE1 and long-TR TE2 in each repetition.

    Axes are physical scanner axes. Times are seconds, lengths are metres,
    angles are degrees and the frequency offset is in hertz. The echo
    rewinder returns to the start of the positive readout trajectory.
    All ADC windows use zero phase. RF-only dummies precede all projections.
    The controller applies shims.
    """
    axes = tuple(projection_axes)
    if not axes or len(set(axes)) != len(axes) or any(axis not in ("x", "y", "z") for axis in axes):
        raise ValueError("Choose distinct projection axes x, y, z.")
    for name, count, minimum in (
        ("n_readout", n_readout, 4), ("n_repetitions", n_repetitions, 1), ("n_dummies", n_dummies, 0),
    ):
        if not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_)) or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    positive = (fov, dwell, te_1, te_2, tr_1, rf_duration, prephasing_time, rewinding_time, spoiling_time,
                spoiler_cycles, *spoiler_extent)
    if (len(spoiler_extent) != 3 or not np.all(np.isfinite((*positive, tr_2_factor, flip_angle_deg, freq_offset)))
            or min(positive) <= 0 or tr_2_factor <= 1 or not 0 < flip_angle_deg < 90):
        raise ValueError("Use finite positive timings, FOV and spoiler settings, TR2 > TR1 and 0 < flip angle < 90 deg.")

    tr_2 = tr_1 * tr_2_factor
    readout_time = n_readout * dwell
    excitation = pp.make_block_pulse(
        np.deg2rad(flip_angle_deg), duration=rf_duration, delay=system.rf_dead_time,
        freq_offset=freq_offset, use="excitation", system=system,
    )
    spoilers = tuple(pp.make_trapezoid(
        axis, area=spoiler_cycles / extent, duration=spoiling_time, system=system,
    ) for axis, extent in zip("xyz", spoiler_extent, strict=True))
    readouts = tuple(pp.make_trapezoid(
        axis, flat_area=n_readout / fov, flat_time=readout_time, system=system,
    ) for axis in axes)
    prephasers = tuple(pp.make_trapezoid(
        gradient.channel, area=-gradient.area / 2, duration=prephasing_time, system=system,
    ) for gradient in readouts)
    rewinders = tuple(pp.make_trapezoid(
        gradient.channel, area=-gradient.area, duration=rewinding_time, system=system,
    ) for gradient in readouts)
    readout = readouts[0]
    adc = pp.make_adc(
        n_readout, dwell=dwell, delay=readout.rise_time, phase_offset=0.0,
        freq_offset=freq_offset, system=system,
    )
    if adc.delay > readout.rise_time or system.adc_dead_time > readout.fall_time:
        raise ValueError("ADC dead time does not fit the readout ramps.")

    rf_center = excitation.delay + pp.calc_rf_center(excitation)[0]
    grad_raster = system.grad_raster_time
    rf_block = np.ceil((pp.calc_duration(excitation) - 1e-12) / grad_raster) * grad_raster
    read_duration = pp.calc_duration(readout, adc)
    rewind_duration = pp.calc_duration(rewinders[0])
    delay_to_te1 = te_1 + rf_center - rf_block - prephasing_time - adc.delay - readout_time / 2
    min_echo_spacing = read_duration + rewind_duration
    inter_echo_delay = te_2 - te_1 - min_echo_spacing
    if inter_echo_delay < -1e-12:
        raise ValueError(f"TE2 must be at least {(te_1 + min_echo_spacing) * 1000:.6g} ms.")
    inter_echo_delay = max(0.0, inter_echo_delay)
    short_duration = rf_block + prephasing_time + delay_to_te1 + read_duration + pp.calc_duration(*spoilers)
    long_duration = short_duration + rewind_duration + inter_echo_delay + read_duration
    delay_tr1 = tr_1 - short_duration
    delay_tr2 = tr_2 - long_duration
    dummy_delay = tr_1 - rf_block
    if min(delay_to_te1, delay_tr1, delay_tr2, dummy_delay) < 0:
        raise ValueError("TE/TR too short for RF, readouts and spoilers.")

    def append_tr(seq: pp.Sequence, kind: SpgrTrKind, axis_index: int) -> None:
        seq.add_block(excitation, pp.make_delay(rf_block))
        if kind == "dummy":
            seq.add_block(pp.make_delay(dummy_delay))
            return
        readout = readouts[axis_index]
        seq.add_block(prephasers[axis_index])
        seq.add_block(pp.make_delay(delay_to_te1))
        seq.add_block(readout, adc)
        if kind == "long":
            seq.add_block(rewinders[axis_index])
            seq.add_block(pp.make_delay(inter_echo_delay))
            seq.add_block(readout, adc)
        seq.add_block(*spoilers)
        seq.add_block(pp.make_delay(delay_tr2 if kind == "long" else delay_tr1))

    definitions = {
        "Name": "spgr", "ProjectionAxes": list(axes), "FOV": fov, "ReadoutSamples": n_readout,
        "DwellTime": dwell, "Repetitions": n_repetitions, "DummyPulses": n_dummies,
        "FlipAngleDeg": flip_angle_deg, "RFDuration": rf_duration, "TE1": te_1, "TE2": te_2,
        "TR1": tr_1, "TR2": tr_2, "TR2Factor": tr_2_factor, "SpoilerCycles": spoiler_cycles,
        "SpoilerExtent": spoiler_extent, "RFBlockDuration": rf_block, "DelayToTE1": delay_to_te1,
        "InterEchoDelay": inter_echo_delay, "DelayTR1": delay_tr1, "DelayTR2": delay_tr2,
        "ReadoutPolarity": [1, 1, 1], "ReadoutArea": readout.area, "RewinderArea": rewinders[0].area,
        "RewindingTime": rewind_duration, "MinimumEchoSpacing": min_echo_spacing,
    }
    return SpgrTrPlan(axes, n_dummies, n_repetitions, system, append_tr, definitions)


def build_spgr(**parameters) -> pp.Sequence:
    """Build the complete SPGR sequence from its shared TR plan."""
    return plan_spgr_trs(**parameters)._assemble()


build_spgr.__signature__ = signature(plan_spgr_trs).replace(return_annotation=pp.Sequence)
