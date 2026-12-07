"""Build a PGSE preparation followed by a nonselective echo train."""

from types import SimpleNamespace

import numpy as np
from numpy.typing import ArrayLike
import pypulseq as pp

from ..rare.rare_echo_train import (
    INITIAL_DELAY, _EchoTrainReadout, _build_echo_train_readout, _check_echo_train_timing,
)
from .diffusion_b import diffusion_b_matrices, preparation_b_value


def build_dwi_echo_train(
    *,
    system: pp.Opts,
    diff_grad_amplitude: float = 10.0,
    diff_direction: ArrayLike = (0, 1, 0),
    diff_flat_time: float = 10e-3,
    diff_ramp_time: float = 1e-3,
    diff_delta: float = 30e-3,
    prep_te: float = 60e-3,
    echo_spacing: float = 10e-3,
    tr: float = 810e-3,
    etl: int = 20,
    n_repetitions: int = 2,
    n_dummies: int = 0,
    n_readout: int = 80,
    dwell: float = 25e-6,
    fov_read: float = 0.2,
    read_axis: str = "z",
    use_read_gradient: bool = False,
    grad_ramp_time: float = 400e-6,
    readout_correction_s: float = 200e-6,
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_prep_deg: float = 180.0,
    flip_ref_deg: ArrayLike = 180.0,
    rf_exc_phase_deg: float = 0.0,
    rf_prep_phase_deg: float = 90.0,
    rf_ref_phase_deg: ArrayLike = 90.0,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build complete trains for dummies and repetitions, in that order.

    Times are in seconds, FOV in metres, diffusion amplitude in mT/m,
    RF frequency offset in Hz and RF angles in degrees. Diffusion direction
    is normalized in physical XYZ. Flat time excludes the ramps and
    separation is measured from lobe start to lobe start. Prep TE is measured
    from excitation centre to preparation echo. EchoTimes includes prep TE.
    The double duration option applies to the refocusing train following preparation.
    """
    train = _build_echo_train_readout(
        system=system, echo_spacing=echo_spacing, tr=tr, etl=etl, n_repetitions=n_repetitions,
        n_dummies=n_dummies, n_readout=n_readout, dwell=dwell, fov_read=fov_read, read_axis=read_axis,
        use_read_gradient=use_read_gradient, grad_ramp_time=grad_ramp_time, readout_correction_s=readout_correction_s,
        rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg,
        rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg, freq_offset=freq_offset,
    )

    return _assemble_dwi_echo_train(
        system, train, diff_grad_amplitude=diff_grad_amplitude, diff_direction=diff_direction,
        diff_flat_time=diff_flat_time, diff_ramp_time=diff_ramp_time, diff_delta=diff_delta,
        prep_te=prep_te, flip_prep_deg=flip_prep_deg, rf_prep_phase_deg=rf_prep_phase_deg,
    )


def _assemble_dwi_echo_train(
    system: pp.Opts, train: _EchoTrainReadout, *,
    diff_grad_amplitude: float, diff_direction: ArrayLike, diff_flat_time: float,
    diff_ramp_time: float, diff_delta: float, prep_te: float,
    flip_prep_deg: float, rf_prep_phase_deg: float,
    phase_encodes: tuple[tuple[SimpleNamespace, ...], ...] = (),
    phase_rewinders: tuple[tuple[SimpleNamespace, ...], ...] = (),
) -> pp.Sequence:
    """Emit the shared PGSE preparation, refocusing train and nominal b-matrices."""
    direction = np.asarray(diff_direction, dtype=float)
    norm = np.linalg.norm(direction)
    if direction.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Supply finite, nonzero diffusion direction proportions in XYZ.")
    direction = direction / norm
    diffusion_inputs = (diff_grad_amplitude, diff_flat_time, diff_ramp_time, diff_delta,
                        prep_te, flip_prep_deg, rf_prep_phase_deg)
    if (not np.all(np.isfinite(diffusion_inputs)) or min(diff_grad_amplitude, diff_flat_time) < 0
            or min(diff_ramp_time, diff_delta, prep_te) <= 0):
        raise ValueError("Invalid diffusion amplitude, timing or preparation RF settings.")

    params = train.definitions
    rf_duration = params["RFDuration"]
    echo_spacing = params["EchoSpacing"]
    etl = params["ETL"]
    tr = params["TR"]
    preparation = pp.make_block_pulse(
        np.deg2rad(flip_prep_deg), duration=rf_duration, delay=system.rf_dead_time,
        phase_offset=np.deg2rad(rf_prep_phase_deg), freq_offset=params["FrequencyOffsetHz"],
        use="refocusing", system=system,
    )
    lobe_duration = diff_flat_time + 2 * diff_ramp_time
    if diff_delta < lobe_duration:
        raise ValueError("Diffusion separation must cover one complete lobe.")
    lobes = [
        pp.make_trapezoid(
            axis, amplitude=diff_grad_amplitude * 1e-3 * system.gamma * component,
            rise_time=diff_ramp_time, flat_time=diff_flat_time, fall_time=diff_ramp_time, system=system,
        )
        for axis, component in zip("xyz", direction) if component != 0 and diff_grad_amplitude != 0
    ]

    # The preparation refocusing centre lies halfway between the two lobes.
    first_lobe_start = (prep_te - diff_delta - lobe_duration) / 2
    second_lobe_start = first_lobe_start + diff_delta
    waits = (
        first_lobe_start + train.rf_center - pp.calc_duration(train.excitation),
        prep_te / 2 - first_lobe_start - lobe_duration - train.rf_center,
        second_lobe_start + train.rf_center - prep_te / 2 - pp.calc_duration(preparation),
        prep_te - second_lobe_start - lobe_duration,
    )
    first_wait = echo_spacing / 2 - pp.calc_duration(train.prephaser) - train.refocusing_center
    last_wait = tr - (INITIAL_DELAY + train.rf_center + prep_te + etl * echo_spacing + train.readout_tail)
    if min(*waits, first_wait, last_wait) < 0:
        raise ValueError("Diffusion timing, preparation TE, echo spacing or TR is infeasible.")

    final_rewinders = phase_rewinders[-1] if phase_rewinders else ()
    if final_rewinders and pp.calc_duration(*final_rewinders) > last_wait + pp.eps:
        raise ValueError("TR does not leave enough time for the final phase rewinder.")

    sequence = pp.Sequence(system)
    for _ in range(params["Dummies"] + params["Repetitions"]):
        sequence.add_block(pp.make_delay(INITIAL_DELAY))
        sequence.add_block(train.excitation)
        sequence.add_block(pp.make_delay(waits[0]))
        sequence.add_block(pp.make_delay(lobe_duration), *lobes)
        sequence.add_block(pp.make_delay(waits[1]))
        sequence.add_block(preparation)
        sequence.add_block(pp.make_delay(waits[2]))
        sequence.add_block(pp.make_delay(lobe_duration), *lobes)
        sequence.add_block(pp.make_delay(waits[3]))
        sequence.add_block(train.prephaser)
        sequence.add_block(pp.make_delay(first_wait))
        train.append_echoes(sequence, phase_encodes=phase_encodes, phase_rewinders=phase_rewinders)
        sequence.add_block(pp.make_delay(last_wait), *final_rewinders)
    _check_echo_train_timing(sequence)

    echo_times = prep_te + np.arange(1, etl + 1) * echo_spacing
    refocusing_times = np.r_[prep_te / 2, prep_te + (np.arange(etl) + 0.5) * echo_spacing]
    excitation_time = INITIAL_DELAY + train.rf_center
    b_matrices = diffusion_b_matrices(sequence, excitation_time + echo_times, excitation_time + refocusing_times)
    preparation_b = preparation_b_value(diff_grad_amplitude, diff_flat_time, diff_ramp_time, diff_delta, system.gamma)
    definitions = dict(
        train.definitions, Name="dwi_echo_train", EchoTimes=echo_times, PreparationTE=prep_te,
        FlipPrepDeg=flip_prep_deg, RFPrepPhaseDeg=rf_prep_phase_deg,
        DiffusionAmplitude_mT_per_m=diff_grad_amplitude, DiffusionDirection=direction,
        DiffusionFlatTime=diff_flat_time, DiffusionRampTime=diff_ramp_time, DiffusionSeparation=diff_delta,
        PreparationB_s_per_mm2=preparation_b, BMatrix_s_per_mm2=b_matrices.ravel(),
        BTrace_s_per_mm2=np.trace(b_matrices, axis1=1, axis2=2),
        BModel="Ideal RF primary spin echo; programmed gradients only; excludes acquisition shims",
    )
    for name, value in definitions.items():
        sequence.set_definition(name, value)
    return sequence
