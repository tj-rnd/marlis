"""Build a nonselective RARE echo train without phase encoding."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numpy.typing import ArrayLike
import pypulseq as pp


INITIAL_DELAY = 500e-6


@dataclass(frozen=True)
class _EchoTrainReadout:
    excitation: SimpleNamespace
    prephaser: SimpleNamespace
    refocusing: tuple[SimpleNamespace, ...]
    adc: SimpleNamespace
    readout: SimpleNamespace
    rf_center: float
    refocusing_center: float
    readout_tail: float
    wait_before_adc: float
    wait_after_adc: float
    definitions: dict

    def append_echoes(
        self, sequence: pp.Sequence, *,
        phase_encodes: tuple[tuple[SimpleNamespace, ...], ...] = (),
        phase_rewinders: tuple[tuple[SimpleNamespace, ...], ...] = (),
    ) -> None:
        for index, pulse in enumerate(self.refocusing):
            if index:
                between_echoes = phase_rewinders[index - 1] if phase_rewinders else ()
                sequence.add_block(pp.make_delay(self.wait_after_adc), *between_echoes)
            sequence.add_block(pulse)
            before_adc = phase_encodes[index] if phase_encodes else ()
            sequence.add_block(pp.make_delay(self.wait_before_adc), *before_adc)
            sequence.add_block(self.readout, self.adc)


def _build_echo_train_readout(
    *, system, echo_spacing, tr, etl, n_repetitions, n_dummies, n_readout, dwell,
    fov_read, read_axis, use_read_gradient, grad_ramp_time, readout_correction_s, rf_duration,
    double_refocus_duration, flip_exc_deg, flip_ref_deg, rf_exc_phase_deg, rf_ref_phase_deg, freq_offset,
) -> _EchoTrainReadout:
    for name, count, minimum in (("etl", etl, 1), ("n_repetitions", n_repetitions, 1),
                                  ("n_dummies", n_dummies, 0), ("n_readout", n_readout, 1)):
        if (not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.bool_))
                or count < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if read_axis not in ("x", "y", "z"):
        raise ValueError("Read axis must be x, y or z.")
    positive = (grad_ramp_time, echo_spacing, tr, dwell, fov_read, rf_duration)
    if (not np.all(np.isfinite((*positive, readout_correction_s, flip_exc_deg, rf_exc_phase_deg, freq_offset)))
            or min(positive) <= 0 or readout_correction_s < 0):
        raise ValueError("Invalid readout timing, FOV or RF settings.")
    if not isinstance(double_refocus_duration, (bool, np.bool_)):
        raise ValueError("Double refocus duration must be a Boolean.")
    refocusing_duration = 2 * rf_duration if double_refocus_duration else rf_duration
    angles = np.asarray(flip_ref_deg, dtype=float)
    phases = np.asarray(rf_ref_phase_deg, dtype=float)
    for name, values in (("flip_ref_deg", angles), ("rf_ref_phase_deg", phases)):
        if values.shape not in ((), (etl,)) or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be one finite value or one per echo.")
    angles = np.broadcast_to(angles, (etl,))
    phases = np.broadcast_to(phases, (etl,))

    excitation = pp.make_block_pulse(
        np.deg2rad(flip_exc_deg), duration=rf_duration, delay=system.rf_dead_time,
        phase_offset=np.deg2rad(rf_exc_phase_deg), freq_offset=freq_offset,
        use="excitation", system=system,
    )
    refocusing = tuple(
        pp.make_block_pulse(
            np.deg2rad(angle), duration=refocusing_duration, delay=system.rf_dead_time,
            phase_offset=np.deg2rad(phase), freq_offset=freq_offset,
            use="refocusing", system=system,
        )
        for angle, phase in zip(angles, phases)
    )
    adc_delay = grad_ramp_time + 2 * readout_correction_s
    adc = pp.make_adc(n_readout, dwell=dwell, delay=adc_delay, freq_offset=freq_offset, system=system)

    acquisition_time = n_readout * dwell
    prephaser_flat = acquisition_time / 2 - grad_ramp_time / 2 + readout_correction_s
    readout_flat = acquisition_time + 2 * readout_correction_s
    if prephaser_flat < 0:
        raise ValueError("Read prephaser plateau is negative.")
    if use_read_gradient:
        amplitude = 1 / (dwell * fov_read)
        prephaser, readout = (
            pp.make_trapezoid(
                read_axis, amplitude=amplitude, rise_time=grad_ramp_time, flat_time=flat,
                fall_time=grad_ramp_time, system=system,
            )
            for flat in (prephaser_flat, readout_flat)
        )
    else:
        prephaser = pp.make_delay(prephaser_flat + 2 * grad_ramp_time)
        readout = pp.make_delay(readout_flat + 2 * grad_ramp_time)

    rf_center = excitation.delay + rf_duration / 2
    refocusing_center = refocusing[0].delay + refocusing_duration / 2
    adc_center = adc.delay + acquisition_time / 2
    readout_tail = pp.calc_duration(readout, adc) - adc_center
    wait_before_adc = echo_spacing / 2 + refocusing_center - pp.calc_duration(refocusing[0]) - adc_center
    wait_after_adc = echo_spacing / 2 - readout_tail - refocusing_center
    if min(wait_before_adc, wait_after_adc) < 0:
        raise ValueError("Echo spacing is too short for the RF and readout events.")

    definitions = dict(
        TR=tr, EchoSpacing=echo_spacing, ETL=etl, Repetitions=n_repetitions,
        Dummies=n_dummies, ReadoutSamples=n_readout, DwellTime=dwell, FOVRead=fov_read,
        ReadAxis=read_axis, UseReadGradient=int(use_read_gradient), InitialDelay=INITIAL_DELAY,
        GradientRampTime=grad_ramp_time, ReadoutCorrectionTime=readout_correction_s, RFDuration=rf_duration,
        FlipExcDeg=flip_exc_deg, FlipRefDeg=angles, RFExcPhaseDeg=rf_exc_phase_deg,
        RFRefPhaseDeg=phases, FrequencyOffsetHz=freq_offset,
    )
    if double_refocus_duration:
        definitions["RFRefocusingDuration"] = refocusing_duration

    return _EchoTrainReadout(
        excitation, prephaser, refocusing, adc, readout, rf_center, refocusing_center,
        readout_tail, wait_before_adc, wait_after_adc, definitions,
    )


def _check_echo_train_timing(sequence: pp.Sequence) -> None:
    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"Pulseq timing check failed: {errors}")


def build_rare_echo_train(
    *,
    system: pp.Opts,
    echo_spacing: float = 10e-3,
    tr: float = 810e-3,
    etl: int = 20,
    n_repetitions: int = 2,
    n_dummies: int = 0,
    n_readout: int = 120,
    dwell: float = 10e-6,
    fov_read: float = 0.2,
    read_axis: str = "z",
    use_read_gradient: bool = False,
    grad_ramp_time: float = 400e-6,
    readout_correction_s: float = 200e-6,
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: ArrayLike = 180.0,
    rf_exc_phase_deg: float = 0.0,
    rf_ref_phase_deg: ArrayLike = 90.0,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build complete trains for dummies and repetitions, in that order.

    Times are in seconds, FOV in metres, RF frequency offset in Hz and RF
    angles in degrees. Echo times are relative to the excitation centre.
    Doubling the refocusing pulse duration leaves its centre and flip angle fixed.
    Disabling the read gradient preserves the RF and ADC timing.
    """
    train = _build_echo_train_readout(
        system=system, echo_spacing=echo_spacing, tr=tr, etl=etl, n_repetitions=n_repetitions,
        n_dummies=n_dummies, n_readout=n_readout, dwell=dwell, fov_read=fov_read, read_axis=read_axis,
        use_read_gradient=use_read_gradient, grad_ramp_time=grad_ramp_time, readout_correction_s=readout_correction_s,
        rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg,
        rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg, freq_offset=freq_offset,
    )
    first_wait = echo_spacing / 2 - pp.calc_duration(train.prephaser) - pp.calc_duration(train.excitation)
    first_wait += train.rf_center - train.refocusing_center
    last_wait = tr - (INITIAL_DELAY + train.rf_center + etl * echo_spacing + train.readout_tail)
    if min(first_wait, last_wait) < 0:
        raise ValueError("Echo spacing or TR is too short for the RARE echo train.")

    sequence = pp.Sequence(system)
    for _ in range(n_dummies + n_repetitions):
        sequence.add_block(pp.make_delay(INITIAL_DELAY))
        sequence.add_block(train.excitation)
        sequence.add_block(train.prephaser)
        sequence.add_block(pp.make_delay(first_wait))
        train.append_echoes(sequence)
        sequence.add_block(pp.make_delay(last_wait))

    definitions = dict(train.definitions, Name="rare_echo_train",
                       EchoTimes=np.arange(1, etl + 1) * echo_spacing)
    for name, value in definitions.items():
        sequence.set_definition(name, value)
    _check_echo_train_timing(sequence)
    return sequence
