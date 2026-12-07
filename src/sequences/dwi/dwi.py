"""Build a single diffusion weighting with the shared RARE readout."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from ..rare.rare import RarePlan, RareTrPlan, plan_rare_trs
from ..rare.rare import reconstruct_rare as reconstruct_dwi
from .diffusion_b import diffusion_b_matrices, preparation_b_value


_B_MODEL = "Ideal RF primary spin echo; programmed gradients only; excludes acquisition shims"
DWI_NAVIGATOR_IMAGING_ETL = 10
_NAVIGATOR_PHASE_STEPS = (
    (0, 0), (0, 0),
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (-1, -1), (1, -1), (-1, 1),
)


@dataclass(frozen=True)
class DwiPlan(RarePlan):
    b_matrices_s_per_mm2: NDArray[np.float64]
    echo_times_s: NDArray[np.float64]


@dataclass(frozen=True)
class DwiTrPlan:
    """Retain the imaging and diffusion timing for building an individual TR."""

    _rare: RareTrPlan
    _system: pp.Opts
    _definitions: dict[str, Any]
    _build_shot: Callable[[int, tuple[tuple[int, int], ...]], pp.Sequence]
    _navigator_phase_steps: tuple[tuple[int, int], ...] = ()

    @property
    def image_count(self) -> int:
        return self._rare.image_count

    @property
    def dummy_count(self) -> int:
        return self._definitions["Dummies"]

    def build_tr(self, index: int, *, dummy: bool = False) -> pp.Sequence:
        """Build and validate one complete TR, numbered from zero within its type."""
        count = self.dummy_count if dummy else self.image_count
        if (not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < count):
            raise ValueError("TR index is outside the selected range.")
        shot = self._build_shot(0 if dummy else index, self._navigator_phase_steps)
        for name, value in self._definitions.items():
            shot.set_definition(name, value)
        return shot

    def _assemble(self) -> DwiPlan:
        n_readout = self._definitions["Matrix"][0]
        navigator_count = len(self._navigator_phase_steps)
        image_counts = self._rare.image_windows_per_shot
        image_lines = np.split(self._rare.image_lines, np.cumsum(image_counts)[:-1])
        shots, matrices, echo_times = [], [], []
        for index, image_count in enumerate(image_counts):
            shot = self._build_shot(index, self._navigator_phase_steps)
            excitation_times, _, refocusing_times, _ = shot.rf_times()
            adc_times, _ = shot.adc_times()
            centers = adc_times.reshape(-1, n_readout).mean(axis=1)
            if len(centers) != image_count + navigator_count:
                raise ValueError("DWI shot ADC count does not match the image and navigator plan.")
            image_centers = centers[:image_count]
            matrices.extend(diffusion_b_matrices(shot, image_centers, np.asarray(refocusing_times)))
            echo_times.extend(image_centers - excitation_times[0])
            shots.append(shot)

        sequence = pp.Sequence(self._system)
        self._rare.append_noise(sequence)
        rows = [(0, -1, -1, -1)] * self._definitions["NoiseWindows"]
        for average in range(self._definitions["Averages"]):
            for index in range(-self.dummy_count, self.image_count):
                dummy = index < 0
                shot_index = max(index, 0)
                shot = shots[shot_index]
                for block_id in shot.block_events:
                    sequence.add_block(shot.get_block(block_id))
                image_kind = 1 if dummy else 2
                rows.extend((image_kind, average, ph2, ph1) for ph2, ph1 in image_lines[shot_index])
                nav_kind = 4 if dummy else 3
                nav_shot = index + self.dummy_count if dummy else index
                rows.extend((nav_kind, average, nav_shot, slot) for slot in range(navigator_count))

        matrices = np.asarray(matrices)
        echo_times = np.asarray(echo_times)
        order_rows = np.asarray(rows, dtype=int)
        definitions = dict(
            self._definitions, BMatrix_s_per_mm2=matrices.ravel(),
            BTrace_s_per_mm2=np.trace(matrices, axis1=1, axis2=2), EchoTimes=echo_times,
            BOrder="First average image windows in acquisition order",
        )
        for name, value in definitions.items():
            sequence.set_definition(name, value)
        valid, errors = sequence.check_timing()
        if not valid:
            raise ValueError(f"Pulseq timing check failed: {errors}")
        for array in (order_rows, matrices, echo_times):
            array.setflags(write=False)
        return DwiPlan(sequence, self._rare.mask, order_rows, matrices, echo_times)


def plan_dwi_trs(
    *,
    system: pp.Opts,
    diff_grad_amplitude: float = 25.0,
    diff_direction: ArrayLike = (0, 0, 1),
    diff_flat_time: float = 20e-3,
    diff_ramp_time: float = 1e-3,
    diff_delta: float = 40e-3,
    prep_te: float = 80e-3,
    echo_spacing: float = 20e-3,
    tr: float = 600e-3,
    fov: tuple[float, float, float] = (.2, .2, .2),
    n_readout: int = 100,
    n_ph1: int = 100,
    n_ph2: int = 1,
    dwell: float = 50e-6,
    etl: int = 10,
    n_averages: int = 1,
    n_dummies: int = 5,
    n_noise: int = 1,
    axes: str = "yzx",
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_prep_deg: float = 180.0,
    flip_ref_deg: ArrayLike = 180.0,
    rf_exc_phase_deg: float = 0.0,
    rf_prep_phase_deg: float = 90.0,
    rf_ref_phase_deg: ArrayLike = 90.0,
    freq_offset: float = 0.0,
    grad_ramp_time: float = 400e-6,
    pe_flattop: float = 600e-6,
    readout_correction_s: float = 200e-6,
    order: str = "in-out",
    elliptical: bool = True,
    partial_fourier: tuple[float, float] = (1.0, 1.0),
    custom_mask: ArrayLike | None = None,
) -> DwiTrPlan:
    """Plan one amplitude and direction without building any complete TRs.

    Times are in seconds, angles in degrees and diffusion amplitude in mT/m.
    Direction is expressed in physical XYZ, independently of read and phase
    axes. Lobe separation is start-to-start and flat time excludes ramps.
    A custom mask selects phase lines in [ph2, ph1] order.
    The double duration option applies to the imaging and navigator
    refocusing pulses. The diffusion preparation uses the base duration.
    Imaging and dummy counts are within one average. Each TR is built
    using its own imaging train and the same programmed preparation.
    """
    direction = np.asarray(diff_direction, dtype=float)
    norm = np.linalg.norm(direction)
    if direction.shape != (3,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Supply finite, nonzero diffusion direction proportions in XYZ.")
    direction = direction / norm
    timing = (diff_grad_amplitude, diff_flat_time, diff_ramp_time, diff_delta, prep_te,
              flip_prep_deg, rf_prep_phase_deg)
    if (not np.all(np.isfinite(timing)) or min(diff_grad_amplitude, diff_flat_time) < 0
            or min(diff_ramp_time, diff_delta, prep_te) <= 0):
        raise ValueError("Diffusion amplitude, timing and RF preparation inputs are invalid.")
    if n_ph1 == n_ph2 == 1:
        raise ValueError("DWI imaging requires phase encoding on at least one axis.")
    for name, value, minimum in (("n_averages", n_averages, 1), ("n_dummies", n_dummies, 0)):
        if (not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_)) or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    phases = np.asarray(rf_ref_phase_deg, dtype=float)
    if phases.shape not in ((), (etl,)) or not np.all(np.isfinite(phases)):
        raise ValueError("Supply one finite refocusing phase or one phase per echo.")

    rare = plan_rare_trs(
        system=system, echo_spacing=echo_spacing, tr=tr, fov=fov, n_readout=n_readout,
        n_ph1=n_ph1, n_ph2=n_ph2, dwell=dwell, etl=etl, n_averages=1, n_dummies=0, n_noise=n_noise,
        axes=axes, rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg,
        order=order, elliptical=elliptical, partial_fourier=partial_fourier, custom_mask=custom_mask,
        grad_ramp_time=grad_ramp_time, pe_flattop=pe_flattop,
        readout_correction_s=readout_correction_s, freq_offset=freq_offset, rf_exc_phase_deg=rf_exc_phase_deg,
        rf_ref_phase_deg=float(phases.flat[0]),
    )
    phases = np.broadcast_to(phases, (etl,))
    prep = pp.make_block_pulse(
        np.deg2rad(flip_prep_deg), duration=rf_duration, delay=system.rf_dead_time,
        phase_offset=np.deg2rad(rf_prep_phase_deg), freq_offset=freq_offset,
        use="refocusing", system=system,
    )
    lobe_time = diff_flat_time + 2 * diff_ramp_time
    if diff_delta < lobe_time:
        raise ValueError("Diffusion separation must cover one complete lobe.")
    if not np.isclose(diff_ramp_time / system.grad_raster_time,
                      round(diff_ramp_time / system.grad_raster_time), rtol=0, atol=1e-8):
        raise ValueError("Diffusion ramp time must fit the gradient raster.")
    lobes = [
        pp.make_trapezoid(
            axis, amplitude=diff_grad_amplitude * 1e-3 * system.gamma * component,
            rise_time=diff_ramp_time, flat_time=diff_flat_time, fall_time=diff_ramp_time,
            system=system,
        )
        for axis, component in zip("xyz", direction) if component != 0 and diff_grad_amplitude != 0
    ]
    center = prep.delay + rf_duration / 2
    rf_time = pp.calc_duration(prep)
    first = (prep_te - diff_delta - lobe_time) / 2
    second = first + diff_delta
    waits = (first + center - rf_time, prep_te / 2 - first - lobe_time - center,
             second + center - prep_te / 2 - rf_time, prep_te + rf_time - center - second - lobe_time)
    if min(waits) < 0:
        raise ValueError("Diffusion lobes and RF do not fit the preparation TE and separation.")

    def build_shot(index: int, navigator_phase_steps: tuple[tuple[int, int], ...]) -> pp.Sequence:
        base = rare._build_tr_with_tail(index, navigator_phase_steps)
        shot = pp.Sequence(system)
        echo = 0
        last = len(base.block_events) - 1
        for position, block_id in enumerate(base.block_events):
            block = base.get_block(block_id)
            if position == last:
                remaining = block.block_duration - prep_te
                if remaining < 0:
                    if navigator_phase_steps:
                        raise ValueError("TR does not leave enough time for diffusion preparation and navigator echoes.")
                    raise ValueError("TR does not leave enough time for diffusion preparation.")
                if remaining > 0:
                    shot.add_block(pp.make_delay(remaining))
                continue
            if block.rf is not None and block.rf.use == "refocusing":
                # Continue the last configured imaging phase through the navigator train.
                block.rf.phase_offset = np.deg2rad(phases[min(echo, etl - 1)])
                echo += 1
            shot.add_block(block)
            if block.rf is not None and block.rf.use == "excitation":
                shot.add_block(pp.make_delay(waits[0]))
                shot.add_block(pp.make_delay(lobe_time), *lobes)
                shot.add_block(pp.make_delay(waits[1]))
                shot.add_block(prep)
                shot.add_block(pp.make_delay(waits[2]))
                shot.add_block(pp.make_delay(lobe_time), *lobes)
                shot.add_block(pp.make_delay(waits[3]))
        valid, errors = shot.check_timing()
        if not valid:
            raise ValueError(f"Pulseq shot timing failed: {errors}")
        return shot

    definitions = dict(
        rare.definitions,
        Name="dwi", Averages=n_averages, Dummies=n_dummies,
        PreparationTE=prep_te, DiffusionAmplitude_mT_per_m=diff_grad_amplitude,
        DiffusionDirection=direction, DiffusionFlatTime=diff_flat_time,
        DiffusionRampTime=diff_ramp_time, DiffusionSeparation=diff_delta,
        PreparationB_s_per_mm2=preparation_b_value(
            diff_grad_amplitude, diff_flat_time, diff_ramp_time, diff_delta, system.gamma,
        ),
        BModel=_B_MODEL, RFPrepPhaseDeg=rf_prep_phase_deg, RFRefPhaseDeg=phases, FlipPrepDeg=flip_prep_deg,
    )
    return DwiTrPlan(rare, system, definitions, build_shot)


def build_dwi(**parameters) -> DwiPlan:
    """Build the complete sequence with first-average b-matrices and TEs in image order."""
    return plan_dwi_trs(**parameters)._assemble()


# The GUI derives its form from the builder signature. Use the same options as the planner.
build_dwi.__signature__ = signature(plan_dwi_trs).replace(return_annotation=DwiPlan)


def plan_dwi_navigator_trs(*, navigators: bool = True, **parameters) -> DwiTrPlan:
    """Plan a ten-echo Cartesian DWI train, optionally appending a 3D navigator.

    Two center lines are acquired at E11/E12, followed by the other eight
    positions of a centered 3 × 3 phase grid. Short image shots continue
    the RF and readout gradient through E10 without recording extra image
    lines. Navigator refocusing repeats the E10 flip angle and RF phase.
    """
    if not isinstance(navigators, (bool, np.bool_)):
        raise ValueError("Navigators must be a Boolean.")
    etl = parameters.setdefault("etl", DWI_NAVIGATOR_IMAGING_ETL)
    if etl != DWI_NAVIGATOR_IMAGING_ETL:
        raise ValueError("DWI navigator imaging echo train length is fixed at ten.")
    plan = plan_dwi_trs(**parameters)
    if not navigators:
        return plan

    definitions = plan._definitions
    steps = np.asarray(_NAVIGATOR_PHASE_STEPS, dtype=int)
    indices = DWI_NAVIGATOR_IMAGING_ETL + np.arange(1, len(steps) + 1)
    definitions = dict(
        definitions,
        NavigatorPhaseSteps=steps.ravel(),
        NavigatorEchoTimes=definitions["PreparationTE"] + indices * definitions["EchoSpacing"],
        ImageWindowsPerShot=plan._rare.image_windows_per_shot,
    )
    return replace(plan, _definitions=definitions, _navigator_phase_steps=_NAVIGATOR_PHASE_STEPS)


def build_dwi_navigator(**parameters) -> DwiPlan:
    """Build the DWI acquisition with its optional per-shot navigator windows."""
    return plan_dwi_navigator_trs(**parameters)._assemble()


def central_line_b_value(plan: DwiPlan) -> float:
    """Return the nominal trace of the acquired line nearest the phase center."""
    order = plan.window_order
    image_lines = order[(order[:, 0] == 2) & (order[:, 1] == 0), 2:]
    _, ph1, ph2 = plan.sequence.definitions["Matrix"]
    center = np.array([(ph2 - 1) / 2, (ph1 - 1) / 2])
    index = int(np.argmin(np.sum((image_lines - center)**2, axis=1)))
    return float(np.trace(plan.b_matrices_s_per_mm2[index]))
