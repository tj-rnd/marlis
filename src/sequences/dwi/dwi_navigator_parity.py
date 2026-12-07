"""Build a phase-encoded DWI echo train for the navigator parity phantom test."""

import numpy as np
from numpy.typing import ArrayLike
import pypulseq as pp

from ..rare.rare_echo_train import _build_echo_train_readout
from .dwi_echo_train import _assemble_dwi_echo_train


IMAGING_ECHO_COUNT = 10
DEFAULT_IMAGE_PHASE_STEPS = (
    (0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (-1, 1), (-1, -1), (1, -1), (2, 0),
)


def build_dwi_navigator_parity(
    *,
    system: pp.Opts,
    diff_grad_amplitude: float = 25.0,
    diff_direction: ArrayLike = (1, 1, 1),
    diff_flat_time: float = 20e-3,
    diff_ramp_time: float = 0.5e-3,
    diff_delta: float = 50e-3,
    prep_te: float = 80e-3,
    echo_spacing: float = 10e-3,
    tr: float = 1.0,
    n_repetitions: int = 8,
    n_dummies: int = 0,
    n_readout: int = 80,
    dwell: float = 60e-6,
    fov: tuple[float, float, float] = (0.2, 0.2, 0.2),
    axes: str = "yzx",
    pe_flattop: float = 600e-6,
    image_phase_steps: ArrayLike = DEFAULT_IMAGE_PHASE_STEPS,
    swap_navigator_pairs: bool = False,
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
    """Repeat one PGSE shot with ten imaging lines and eight navigator echoes.

    The default imaging lines cover the central 3 × 3 phase grid then one
    step farther along the first phase axis. Every repetition uses the same
    requested imaging lines. A navigator pair reads the same line twice,
    first at an odd echo and then at an even echo.

    Axes and FOV are in (readout, first phase, second phase) order. Phase
    steps are signed pairs in units of 1/FOV, independent of diffusion
    direction in physical XYZ. Times are in seconds, FOV in metres, diffusion
    amplitude in mT/m, frequency offset in Hz and RF angles in degrees.
    Phase-encoding flat-top time excludes both gradient ramps.
    The double duration option applies to the imaging and navigator RF train.
    """
    if not isinstance(axes, str) or sorted(axes) != ["x", "y", "z"]:
        raise ValueError("Axes must be a permutation of xyz (read, phase 1, phase 2).")
    fov_values = np.asarray(fov, dtype=float)
    if fov_values.shape != (3,) or not np.all(np.isfinite(fov_values)) or np.any(fov_values <= 0):
        raise ValueError("FOV must contain three positive finite lengths.")
    if not np.isfinite(pe_flattop) or pe_flattop <= 0:
        raise ValueError("Phase-encoding flat-top time must be positive and finite.")
    if not isinstance(swap_navigator_pairs, (bool, np.bool_)):
        raise ValueError("Swap navigator pairs must be a Boolean.")
    image_steps = np.asarray(image_phase_steps, dtype=float)
    if (image_steps.shape != (IMAGING_ECHO_COUNT, 2) or not np.all(np.isfinite(image_steps))
            or not np.array_equal(image_steps, np.rint(image_steps))):
        raise ValueError("Imaging phase steps must contain ten pairs of finite integers.")

    y_pair, z_pair = ((1, 0), (0, 1))
    first, second = (z_pair, y_pair) if swap_navigator_pairs else (y_pair, z_pair)
    navigator_steps = np.repeat(((0, 0), first, second, (0, 0)), 2, axis=0)
    steps = np.concatenate((image_steps, navigator_steps))
    phase_areas = steps / fov_values[1:]
    train = _build_echo_train_readout(
        system=system, echo_spacing=echo_spacing, tr=tr, etl=len(steps),
        n_repetitions=n_repetitions, n_dummies=n_dummies, n_readout=n_readout, dwell=dwell,
        fov_read=float(fov_values[0]), read_axis=axes[0], use_read_gradient=True,
        grad_ramp_time=grad_ramp_time, readout_correction_s=readout_correction_s,
        rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg,
        rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg, freq_offset=freq_offset,
    )
    duration = pe_flattop + 2 * grad_ramp_time
    if duration > min(train.wait_before_adc, train.wait_after_adc) + pp.eps:
        raise ValueError("Echo spacing is too short for the phase-encoding lobes and rewinders.")
    amplitude = np.max(np.abs(phase_areas)) / (pe_flattop + grad_ramp_time)
    if amplitude > system.max_grad + pp.eps or amplitude / grad_ramp_time > system.max_slew * (1 + pp.eps):
        raise ValueError("Phase encoding exceeds gradient or slew limits. Increase phase-encoding flat-top time.")

    def make_phase_lobes(sign):
        return tuple(
            tuple(
                pp.make_trapezoid(
                    axis, amplitude=float(sign * area / (pe_flattop + grad_ramp_time)),
                    flat_time=pe_flattop, rise_time=grad_ramp_time, fall_time=grad_ramp_time, system=system,
                )
                for axis, area in zip(axes[1:], row) if area != 0
            )
            for row in phase_areas
        )

    sequence = _assemble_dwi_echo_train(
        system, train, diff_grad_amplitude=diff_grad_amplitude, diff_direction=diff_direction,
        diff_flat_time=diff_flat_time, diff_ramp_time=diff_ramp_time, diff_delta=diff_delta,
        prep_te=prep_te, flip_prep_deg=flip_prep_deg, rf_prep_phase_deg=rf_prep_phase_deg,
        phase_encodes=make_phase_lobes(1), phase_rewinders=make_phase_lobes(-1),
    )
    definitions = dict(
        Name="dwi_navigator_parity", ImagingEchoCount=IMAGING_ECHO_COUNT,
        PhaseEncodingSteps=steps.astype(int).ravel(), PhaseEncodingCyclesPerM=phase_areas.ravel(),
        PhaseEncodingAxes=axes[1:], PhaseEncodingFOV=fov_values[1:],
        SwapNavigatorPairs=int(swap_navigator_pairs), PEFlatTopTime=pe_flattop,
    )
    for name, value in definitions.items():
        sequence.set_definition(name, value)
    return sequence
