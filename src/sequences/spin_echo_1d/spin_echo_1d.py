"""Build and reconstruct a one-dimensional spin echo projection."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp


def build_spin_echo_1d(
    *,
    system: pp.Opts,
    te: float = 10e-3,
    tr: float = 500e-3,
    fov: float = 0.2,
    axis: str = "z",
    rf_duration: float = 200e-6,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: float = 180.0,
    grad_ramp_time: float = 500e-6,
    eddy_current_corr: float = 0.0,
    n_readout: int = 64,
    dwell: float = 50e-6,
    n_scans: int = 1,
    freq_offset: float = 0.0,
    tx_exc_phase_deg: float = 0.0,
    tx_ref_phase_deg: float = 0.0,
    gradient_delay: float = 0.0,
) -> pp.Sequence:
    """Build one projection axis with matching prephaser and readout polarity.

    Times are in seconds, FOV in metres and angles in degrees. Gradient
    delay and eddy-current correction extend the plateau before ADC.
    Hardware gradient latency compensation belongs to the controller.
    """
    for name, count in (("n_readout", n_readout), ("n_scans", n_scans)):
        if (not isinstance(count, (int, np.integer))
                or isinstance(count, (bool, np.bool_)) or count < 1):
            raise ValueError(f"{name} must be a positive integer.")
    times = (te, tr, rf_duration, grad_ramp_time, dwell)
    settings = (fov, flip_exc_deg, flip_ref_deg, freq_offset, tx_exc_phase_deg,
                tx_ref_phase_deg, gradient_delay, eddy_current_corr)
    if axis not in ("x", "y", "z") or not np.all(np.isfinite(times + settings)) or min(*times, fov) <= 0:
        raise ValueError("Choose x/y/z, finite inputs, and positive times and FOV.")
    steps = rf_duration / system.rf_raster_time
    if not np.isclose(steps, round(steps), rtol=0, atol=1e-6):
        raise ValueError("RF duration must fit the RF raster.")

    excitation = pp.make_block_pulse(
        np.deg2rad(flip_exc_deg), duration=rf_duration, delay=system.rf_dead_time,
        freq_offset=freq_offset, phase_offset=np.deg2rad(tx_exc_phase_deg),
        system=system, use="excitation",
    )
    refocusing = pp.make_block_pulse(
        np.deg2rad(flip_ref_deg), duration=rf_duration, delay=system.rf_dead_time,
        freq_offset=freq_offset, phase_offset=np.deg2rad(tx_ref_phase_deg),
        system=system, use="refocusing",
    )
    acquisition_time = n_readout * dwell
    ramp = grad_ramp_time
    compensation = gradient_delay + eddy_current_corr
    pre_flat = acquisition_time / 2 - ramp / 2
    if pre_flat < 0 or compensation < 0:
        raise ValueError("Prephaser plateau and combined pre-ADC compensation must be nonnegative.")
    if ramp + compensation < system.adc_dead_time:
        raise ValueError("ADC dead time exceeds the intended acquisition delay.")
    adc = pp.make_adc(n_readout, dwell=dwell, delay=ramp + compensation,
                      freq_offset=freq_offset, system=system)
    read_amplitude = 1 / (dwell * fov)
    pre = pp.make_trapezoid(axis, amplitude=read_amplitude, rise_time=ramp,
                            flat_time=pre_flat, fall_time=ramp, system=system)
    read = pp.make_trapezoid(axis, amplitude=read_amplitude, rise_time=ramp,
                             flat_time=compensation + acquisition_time, fall_time=ramp, system=system)

    exc_duration, ref_duration = pp.calc_duration(excitation), pp.calc_duration(refocusing)
    exc_center = excitation.delay + rf_duration / 2
    ref_center = refocusing.delay + rf_duration / 2
    pre_duration = pp.calc_duration(pre)
    delay_ref = te / 2 + exc_center - exc_duration - pre_duration - ref_center
    delay_read = te / 2 + ref_center - ref_duration - adc.delay - acquisition_time / 2
    shot_duration = exc_duration + pre_duration + delay_ref + ref_duration + delay_read + pp.calc_duration(read, adc)
    delay_tr = tr - shot_duration
    if min(delay_ref, delay_read, delay_tr) < 0:
        raise ValueError("TE/TR too short for RF, gradients and ADC.")

    sequence = pp.Sequence(system)
    for _ in range(n_scans):
        sequence.add_block(excitation)
        sequence.add_block(pre)
        sequence.add_block(pp.make_delay(delay_ref))
        sequence.add_block(refocusing)
        sequence.add_block(pp.make_delay(delay_read))
        sequence.add_block(read, adc)
        sequence.add_block(pp.make_delay(delay_tr))

    for name, value in {
        "Name": "spin_echo_1d", "TE": te, "TR": tr, "FOV": fov, "Axis": axis,
        "ReadoutSamples": n_readout, "DwellTime": dwell, "Scans": n_scans,
        "GradientDelay": gradient_delay, "EddyCurrentCorrection": eddy_current_corr,
        "ADCShift": 0.0, "ReadGradient_Hz_per_m": read_amplitude,
        "PrephaserArea": pre.area, "GradientRampTime": ramp,
    }.items():
        sequence.set_definition(name, value)
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


@dataclass(frozen=True)
class Projection1D:
    time_s: NDArray[np.float64]
    average: NDArray[np.complexfloating]
    position_m: NDArray[np.float64]
    projection: NDArray[np.complexfloating]
    effective_fov_m: float


def _projection_input(windows, *, dwell_s, fov_m, requested_dwell_s):
    samples = np.asarray(windows)
    if (samples.ndim != 2 or min(samples.shape) == 0 or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex windows in nonempty [scan, sample] order.")
    if not np.all(np.isfinite((dwell_s, fov_m, requested_dwell_s))) or min(dwell_s, fov_m, requested_dwell_s) <= 0:
        raise ValueError("Supply positive, finite FOV and sample intervals.")
    fov = fov_m * requested_dwell_s / dwell_s
    if not np.isfinite(fov) or fov <= 0:
        raise ValueError("Effective FOV must be positive and finite.")
    average = samples.mean(axis=0)
    position = (np.arange(average.size) - average.size // 2) * fov / average.size
    return average, position, fov


def analyze_spin_echo_1d(
    windows: ArrayLike, *, dwell_s: float, fov_m: float, requested_dwell_s: float,
) -> Projection1D:
    """Return the complex projection in the forward-FFT display convention."""
    average, position, fov = _projection_input(
        windows, dwell_s=dwell_s, fov_m=fov_m, requested_dwell_s=requested_dwell_s,
    )
    projection = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(average)))
    if not np.all(np.isfinite(projection)):
        raise ValueError("Projection must be finite.")
    time_s = (np.arange(average.size) + 0.5) * dwell_s
    return Projection1D(time_s, average, position, projection, fov)
