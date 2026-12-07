"""Build and reconstruct nonselective Cartesian RARE imaging."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from inspect import signature
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from .sampling import rare_sampling


@dataclass(frozen=True)
class RarePlan:
    sequence: pp.Sequence
    mask: NDArray[np.bool_]
    window_order: NDArray[np.int_]


@dataclass(frozen=True)
class RareTrPlan:
    """Retain phase-encode coordinates and emit only the requested repetition."""

    mask: NDArray[np.bool_]
    definitions: Mapping[str, Any]
    _system: pp.Opts
    _phase_plan: NDArray[np.int_]
    _append_image_tr: Callable[[pp.Sequence, int, tuple[tuple[int, int], ...]], None]
    _append_noise_tr: Callable[[pp.Sequence], None]

    @property
    def image_count(self) -> int:
        return len(self._phase_plan)

    @property
    def dummy_count(self) -> int:
        return self.definitions["Dummies"]

    @property
    def image_lines(self) -> NDArray[np.int_]:
        """Return [ph2, ph1] lines in the order of one imaging average."""
        return self._phase_plan[self._phase_plan[..., 0] >= 0]

    @property
    def image_windows_per_shot(self) -> NDArray[np.int_]:
        """Return the count of image windows in each shot of an average."""
        return np.count_nonzero(self._phase_plan[..., 0] >= 0, axis=1)

    def build_tr(self, index: int, *, dummy: bool = False) -> pp.Sequence:
        """Build a complete TR, indexed from zero within image or dummy TRs."""
        count = self.dummy_count if dummy else self.image_count
        if (not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < count):
            raise ValueError("TR index is outside the selected range.")
        return self._build_tr_with_tail(0 if dummy else index, ())

    def _build_tr_with_tail(self, index: int, phase_steps: tuple[tuple[int, int], ...]) -> pp.Sequence:
        sequence = pp.Sequence(self._system)
        self._append_image_tr(sequence, index, phase_steps)
        _check_rare_timing(sequence)
        return sequence

    def append_noise(self, sequence: pp.Sequence) -> None:
        """Append the configured leading noise repetitions."""
        for _ in range(self.definitions["NoiseWindows"]):
            self._append_noise_tr(sequence)

    def _assemble(self) -> RarePlan:
        sequence = pp.Sequence(self._system)
        self.append_noise(sequence)
        for _ in range(self.definitions["Averages"]):
            for index in range(-self.dummy_count, self.image_count):
                self._append_image_tr(sequence, max(index, 0), ())
        for name, value in self.definitions.items():
            sequence.set_definition(name, value)
        _check_rare_timing(sequence)

        rows = [(0, -1, -1, -1)] * self.definitions["NoiseWindows"]
        first = self._phase_plan[0][self._phase_plan[0, :, 0] >= 0]
        points = self.image_lines
        for average in range(self.definitions["Averages"]):
            for _ in range(self.dummy_count):
                rows.extend((1, average, int(i2), int(i1)) for i2, i1 in first)
            rows.extend((2, average, int(i2), int(i1)) for i2, i1 in points)
        window_order = np.asarray(rows, dtype=int)
        window_order.setflags(write=False)
        return RarePlan(sequence, self.mask, window_order)


def _check_rare_timing(sequence: pp.Sequence) -> None:
    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"Timing check failed; parameters are not rounded: {errors}")


def plan_rare_trs(
    *,
    system: pp.Opts,
    echo_spacing: float = 10e-3,
    tr: float = 210e-3,
    fov: tuple[float, float, float] = (0.2, 0.2, 0.2),
    n_readout: int = 200,
    n_ph1: int = 200,
    n_ph2: int = 1,
    dwell: float = 25e-6,
    etl: int = 10,
    n_averages: int = 1,
    n_dummies: int = 5,
    n_noise: int = 1,
    axes: str = "yzx",
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: ArrayLike = 180.0,
    inversion_time: float | None = None,
    inversion_spoiler_flattop: float | None = 10e-3,
    flip_inv_deg: float = 180.0,
    order: str = "in-out-ph1",
    elliptical: bool = False,
    partial_fourier: tuple[float, float] = (1.0, 1.0),
    custom_mask: ArrayLike | None = None,
    grad_ramp_time: float = 400e-6,
    pe_flattop: float = 600e-6,
    readout_correction_s: float = 200e-6,
    freq_offset: float = 0.0,
    rf_exc_phase_deg: float = 0.0,
    rf_ref_phase_deg: float = 90.0,
) -> RareTrPlan:
    """Plan Cartesian encoding and timings for on-demand RARE repetitions.

    Times are in seconds, FOV in metres and angles in degrees.
    The phase encoding flat-top excludes both gradient ramps.
    Double refocusing duration preserves the flip angles and echo spacing.
    With inversion enabled, a spoiler flat-top of zero or None omits the gradient.
    Axes specify readout, then the two phase-encoding directions. A first
    phase dimension of one is allowed. A second dimension of one produces
    a projection with no slice selection. Dummy shots carry ADC windows
    that stay out of reconstruction. The transmit phases are fixed across
    averages, inversion uses the excitation phase, and every ADC has zero phase.
    """
    return _plan_cartesian_trs(
        sequence_name="rare", sampling=rare_sampling, system=system,
        echo_spacing=echo_spacing, tr=tr, fov=fov, n_readout=n_readout,
        n_ph1=n_ph1, n_ph2=n_ph2, dwell=dwell, etl=etl,
        n_averages=n_averages, n_dummies=n_dummies, n_noise=n_noise, axes=axes,
        rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg,
        inversion_time=inversion_time, inversion_spoiler_flattop=inversion_spoiler_flattop,
        flip_inv_deg=flip_inv_deg, order=order, elliptical=elliptical,
        partial_fourier=partial_fourier, custom_mask=custom_mask,
        grad_ramp_time=grad_ramp_time, pe_flattop=pe_flattop,
        readout_correction_s=readout_correction_s, freq_offset=freq_offset,
        rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg,
    )


def _plan_cartesian_trs(
    *, sequence_name, sampling, system, echo_spacing, tr, fov, n_readout,
    n_ph1, n_ph2, dwell, etl, n_averages, n_dummies, n_noise, axes, rf_duration,
    flip_exc_deg, flip_ref_deg, inversion_time, inversion_spoiler_flattop,
    flip_inv_deg, order, elliptical, partial_fourier, custom_mask,
    grad_ramp_time, pe_flattop, readout_correction_s, freq_offset,
    rf_exc_phase_deg, rf_ref_phase_deg, double_refocus_duration=False,
) -> RareTrPlan:
    """Build Cartesian echo train timings and blocks around the chosen sampling plan."""
    noise_delay = 100e-6
    adc_shift = 0.0
    ramp = grad_ramp_time

    if len(axes) != 3 or set(axes) != set("xyz"):
        raise ValueError("Axes must be a permutation of xyz (read, ph1, ph2).")
    if len(fov) != 3 or not np.all(np.isfinite(fov)) or not np.all(np.asarray(fov) > 0):
        raise ValueError("Provide three positive FOVs.")
    if any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1 for n in (n_readout, n_averages)):
        raise ValueError("Readout and average counts must be positive integers.")
    if not isinstance(n_dummies, (int, np.integer)) or isinstance(n_dummies, (bool, np.bool_)) or n_dummies < 0:
        raise ValueError("Dummy count must be a nonnegative integer.")
    timing = (dwell, ramp, rf_duration, echo_spacing, tr)
    other = (freq_offset, rf_exc_phase_deg, rf_ref_phase_deg, readout_correction_s, flip_exc_deg, flip_inv_deg)
    if not np.all(np.isfinite(timing + other)) or min(timing) <= 0 or readout_correction_s < 0:
        raise ValueError("Invalid timing, phase, flip angle or frequency.")
    if inversion_time is not None and (not np.isfinite(inversion_time) or inversion_time <= 0):
        raise ValueError("Inversion time must be positive and finite.")
    if not np.isfinite(pe_flattop) or pe_flattop < 0:
        raise ValueError("Phase encoding flat-top time must be finite and nonnegative.")
    pe_flat_ticks = pe_flattop / system.grad_raster_time
    if not np.isclose(pe_flat_ticks, round(pe_flat_ticks), rtol=0, atol=1e-6):
        raise ValueError("Phase encoding flat-top time must fit the gradient raster.")
    if not np.isclose(rf_duration/system.rf_raster_time, round(rf_duration/system.rf_raster_time), rtol=0, atol=1e-6):
        raise ValueError("RF duration must fit the raster; no rounding is applied.")
    if not isinstance(double_refocus_duration, (bool, np.bool_)):
        raise ValueError("Double refocus duration must be true or false.")
    refocus_duration = 2 * rf_duration if double_refocus_duration else rf_duration
    refocus_center_shift = (refocus_duration - rf_duration) / 2
    center_shift_ticks = refocus_center_shift / system.block_duration_raster
    if not np.isclose(center_shift_ticks, round(center_shift_ticks), rtol=0, atol=1e-6):
        raise ValueError("Double refocus duration cannot preserve RF centers on the block raster. "
                         "Choose an RF duration that is a multiple of two block raster intervals.")
    adc_delay = ramp + 2 * readout_correction_s
    if adc_delay < system.adc_dead_time:
        raise ValueError("ADC dead time exceeds the intended readout delay.")
    if not isinstance(n_noise, (int, np.integer)) or isinstance(n_noise, (bool, np.bool_)) or n_noise < 0:
        raise ValueError("Noise count must be a nonnegative integer.")
    mask, plan = sampling(n_ph1, n_ph2, etl, order, elliptical, partial_fourier, custom_mask)

    # Together the two linear ramps contribute one ramp duration to the equivalent area time.
    pe_effective_time = pe_flattop + ramp
    phase_amplitudes = [
        ((np.arange(n) - (n - 1) / 2) / f) / pe_effective_time
        for n, f in zip((n_ph1, n_ph2), fov[1:])
    ]
    peak_phase_amplitude = max(
        np.max(np.abs(amplitudes[selected]))
        for amplitudes, selected in zip(phase_amplitudes, (mask.any(axis=0), mask.any(axis=1)))
    )
    if peak_phase_amplitude > system.max_grad + pp.eps:
        raise ValueError("Phase encoding exceeds the gradient amplitude limit. "
                         "Increase the phase encoding flat-top time.")
    if peak_phase_amplitude / ramp > system.max_slew * (1 + pp.eps):
        raise ValueError("Phase encoding exceeds the gradient slew limit. "
                         "Increase the phase encoding flat-top time.")

    ref_angles = np.asarray(flip_ref_deg, dtype=float)
    if ref_angles.shape not in ((), (etl,)) or not np.all(np.isfinite(ref_angles)):
        raise ValueError("Supply a finite refocusing angle or one angle per echo.")
    ref_angles = np.broadcast_to(ref_angles, (etl,))
    exc_phase = np.deg2rad(rf_exc_phase_deg)
    ref_phase = np.deg2rad(rf_ref_phase_deg)
    exc = pp.make_block_pulse(np.deg2rad(flip_exc_deg), duration=rf_duration,
                             delay=system.rf_dead_time, freq_offset=freq_offset, phase_offset=exc_phase,
                             system=system, use="excitation")
    refs = [pp.make_block_pulse(np.deg2rad(angle), duration=refocus_duration,
                              delay=system.rf_dead_time, freq_offset=freq_offset, phase_offset=ref_phase,
                              system=system, use="refocusing")
            for angle in ref_angles]
    inv = None
    spoiler_flat = 0.0
    if inversion_time is not None:
        spoiler_flat = 0.0 if inversion_spoiler_flattop is None else inversion_spoiler_flattop
        if not np.isfinite(spoiler_flat) or spoiler_flat < 0:
            raise ValueError("Inversion spoiler flat-top time must be finite and nonnegative.")
        inv = pp.make_block_pulse(np.deg2rad(flip_inv_deg), duration=rf_duration,
                                 delay=system.rf_dead_time, freq_offset=freq_offset, phase_offset=exc_phase,
                                 system=system, use="inversion")
    acq_time = n_readout*dwell
    adc = pp.make_adc(n_readout, dwell=dwell, delay=adc_delay,
                      freq_offset=freq_offset, phase_offset=0.0, system=system)

    noise_adc = None
    if n_noise:
        if noise_delay < system.adc_dead_time:
            raise ValueError("ADC dead time exceeds the intended noise delay.")
        noise_adc = pp.make_adc(n_readout, dwell=dwell, delay=noise_delay,
                                freq_offset=freq_offset, phase_offset=0.0, system=system)
        if pp.calc_duration(noise_adc) > tr:
            raise ValueError("Noise ADC does not fit within TR.")

    read_amp = 1/(dwell*fov[0])
    pe_duration = pe_effective_time + ramp
    pre_flat = acq_time/2-ramp/2+readout_correction_s
    pre_duration = pre_flat+2*ramp
    read_duration = 2*ramp+acq_time+2*readout_correction_s
    spoiler_duration = spoiler_flat+2*ramp if spoiler_flat > 0 else 0.0
    if pre_flat < 0:
        raise ValueError("Negative read prephaser plateau; increase acquisition duration.")

    rf_time = pp.calc_duration(exc)
    refocus_time = pp.calc_duration(refs[0])
    refocus_center = refs[0].delay+refocus_duration/2
    adc_center = adc.delay+acq_time/2
    # Keep the RF centers and readout times fixed as the refocusing pulse grows.
    delay_ref = echo_spacing/2-rf_time-pre_duration-refocus_center_shift
    delay_read = echo_spacing/2+refocus_center-refocus_time-pe_duration-adc_center+adc_shift
    delay_next = echo_spacing/2+adc_center-read_duration-pe_duration-refocus_center-adc_shift
    inv_delay = 0.0 if inv is None else inversion_time-rf_time-spoiler_duration
    if double_refocus_duration and min(delay_ref, delay_read, delay_next) < -1e-12:
        raise ValueError("The doubled refocusing pulse does not fit. Increase the echo spacing.")
    if min(delay_ref, delay_read, delay_next, inv_delay) < -1e-12:
        raise ValueError("Echo spacing or TI too short for RF, gradients and ADC.")

    preparation = 0 if inv is None else rf_time+spoiler_duration+inv_delay
    train_start = rf_time+pre_duration+delay_ref
    echo_time = refocus_time+2*pe_duration+delay_read+read_duration+delay_next

    def final_delay(echo_count):
        return tr-preparation-(train_start+echo_count*echo_time)

    longest_train = int(np.count_nonzero(plan[..., 0] >= 0, axis=1).max())
    if final_delay(longest_train) < -1e-12:
        raise ValueError("TR too short; timing is not extended.")

    def add_block(sequence, duration, rf=None, acquisition=None, lobes=()):
        if duration <= 1e-12:
            return
        events = [pp.make_delay(duration)]
        if rf is not None:
            events.append(rf)
        if acquisition is not None:
            events.append(acquisition)
        for channel, amp in lobes:
            if amp != 0:
                events.append(pp.make_trapezoid(channel, amplitude=amp, rise_time=ramp,
                                               flat_time=duration-2*ramp, fall_time=ramp, system=system))
        sequence.add_block(*events)

    def append_echo(sequence, refocusing, encoding, acquisition):
        add_block(sequence, refocus_time, rf=refocusing)
        add_block(sequence, pe_duration, lobes=encoding)
        add_block(sequence, delay_read)
        add_block(sequence, read_duration, acquisition=acquisition, lobes=[(axes[0], read_amp)])
        add_block(sequence, pe_duration, lobes=[(c, -a) for c, a in encoding])
        add_block(sequence, delay_next)

    def append_image_tr(sequence, index, trailing_phase_steps):
        points = plan[index]
        points = points[points[:, 0] >= 0]
        if inv is not None:
            add_block(sequence, rf_time, rf=inv)
            add_block(sequence, spoiler_duration, lobes=[(axes[1], read_amp)])
            add_block(sequence, inv_delay)
        add_block(sequence, rf_time, rf=exc)
        add_block(sequence, pre_duration, lobes=[(axes[0], read_amp)])
        add_block(sequence, delay_ref)
        for echo, (i2, i1) in enumerate(points):
            encoding = [(axes[1], phase_amplitudes[0][i1]),
                        (axes[2], phase_amplitudes[1][i2])]
            append_echo(sequence, refs[echo], encoding, adc)
        if not trailing_phase_steps:
            add_block(sequence, final_delay(len(points)))
            return

        remaining = final_delay(etl + len(trailing_phase_steps))
        if remaining <= 1e-12:
            raise ValueError("TR does not leave time for the navigator echo train.")
        trailing_amplitudes = np.asarray(trailing_phase_steps) / (np.asarray(fov[1:]) * pe_effective_time)
        peak = np.max(np.abs(trailing_amplitudes))
        if peak > system.max_grad + pp.eps or peak / ramp > system.max_slew * (1 + pp.eps):
            raise ValueError("Navigator phase encoding exceeds gradient or slew limits. "
                             "Increase the phase encoding flat-top time.")
        # Maintain the RF and readout gradient history through every imaging slot.
        for echo in range(len(points), etl):
            append_echo(sequence, refs[echo], (), None)
        for amplitudes in trailing_amplitudes:
            append_echo(sequence, refs[-1], tuple(zip(axes[1:], amplitudes, strict=True)), adc)
        add_block(sequence, remaining)

    def append_noise_tr(sequence):
        add_block(sequence, tr, acquisition=noise_adc)

    definitions = dict(Name=sequence_name, EchoSpacing=echo_spacing, TR=tr, FOV=fov,
                       Matrix=[n_readout, n_ph1, n_ph2], ETL=etl, Averages=n_averages,
                       Dummies=n_dummies, NoiseWindows=n_noise, NoiseDelay=noise_delay,
                       RFExcPhaseDeg=rf_exc_phase_deg, RFRefPhaseDeg=rf_ref_phase_deg,
                       Shots=len(plan), Axes=axes, Order=order, DwellTime=dwell,
                       GradientRampTime=ramp, ReadoutCorrectionTime=readout_correction_s,
                       ADCShift=adc_shift,
                       PrephaserFlat=pre_flat, PEFlatTopTime=pe_flattop, PEAreaTime=pe_effective_time,
                       DelayToFirstRefocusing=delay_ref, DelayToReadout=delay_read,
                       DelayToNextRefocusing=delay_next,
                       ReadGradient_Hz_per_m=read_amp, PrephaserArea=read_amp*(pre_flat+ramp))
    if double_refocus_duration:
        definitions["RFRefocusingDuration"] = refocus_duration
    if inv is not None:
        definitions.update(InversionTime=inversion_time, InversionDelay=inv_delay, InversionSpoilerFlat=spoiler_flat)
    mask.setflags(write=False)
    plan.setflags(write=False)
    return RareTrPlan(mask, MappingProxyType(definitions), system, plan, append_image_tr, append_noise_tr)


def build_rare(**parameters) -> RarePlan:
    """Return a Pulseq program, phase mask and ADC mapping in acquisition order."""
    return plan_rare_trs(**parameters)._assemble()


# The GUI derives its form from the builder signature. Use the same options as the planner.
build_rare.__signature__ = signature(plan_rare_trs).replace(return_annotation=RarePlan)


@dataclass(frozen=True)
class RareReconstruction:
    kspace: NDArray[np.complexfloating]
    image: NDArray[np.complexfloating]
    repetitions: NDArray[np.int_]
    fov_m: tuple[float, float, float]


def reconstruct_rare(
    windows: ArrayLike,
    window_order: NDArray[np.int_],
    *,
    matrix: tuple[int, int, int],
    n_averages: int,
    fov_m: tuple[float, float, float],
    requested_dwell_s: float,
    dwell_s: float,
) -> RareReconstruction:
    """Reconstruct the contiguous prefix of ADC windows, averaging acquired lines.

    Output axes are [ph2, ph1, readout]. Noise, dummy and navigator windows are ignored.
    Unreceived and unselected lines are zero. The readout FOV uses effective dwell.
    """
    n_readout, n_ph1, n_ph2 = matrix
    data = np.asarray(windows)
    order = np.asarray(window_order)
    if (data.ndim != 2 or data.shape[1] != n_readout or not np.iscomplexobj(data)
            or not np.all(np.isfinite(data))):
        raise ValueError("Supply finite complex windows in [window, readout] order.")
    if (order.ndim != 2 or order.shape != (len(data), 4) or order.dtype.kind not in "iu"
            or not np.all(np.isin(order[:, 0], [0, 1, 2, 3, 4]))):
        raise ValueError("Supply one valid ADC mapping row per received window.")
    if (len(fov_m) != 3 or not np.all(np.isfinite((*fov_m, dwell_s, requested_dwell_s)))
            or min(*fov_m, dwell_s, requested_dwell_s) <= 0 or min(*matrix, n_averages) <= 0):
        raise ValueError("RARE geometry and dwell must be positive and finite.")

    image_rows = order[:, 0] == 2
    coordinates = order[image_rows, 1:]
    bounds = (n_averages, n_ph2, n_ph1)
    if (np.any(coordinates < 0) or np.any(coordinates >= bounds)
            or len(np.unique(coordinates, axis=0)) != len(coordinates)):
        raise ValueError("Invalid or duplicate RARE image coordinates.")
    average, ph2, ph1 = coordinates.T
    kspace = np.zeros((n_ph2, n_ph1, n_readout), dtype=np.result_type(data.dtype, np.complex128))
    repetitions = np.zeros((n_ph2, n_ph1), dtype=int)
    # Match the reference summation order across averages for each phase line.
    for index in np.unique(average):
        lines = average == index
        kspace[ph2[lines], ph1[lines]] += data[image_rows][lines]
        repetitions[ph2[lines], ph1[lines]] += 1
    kspace /= np.maximum(repetitions, 1)[..., None]
    image = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(kspace), norm="ortho"))
    return RareReconstruction(kspace, image, repetitions,
                              (fov_m[0] * requested_dwell_s / dwell_s, *fov_m[1:]))
