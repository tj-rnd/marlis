"""Build and analyze a gradient-free single spin echo."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp


DEFAULT_RF_DURATION_S = 200e-6


def build_spin_echo(
    *,
    system: pp.Opts,
    te: float = 150e-3,
    tr: float = 1.0,
    rf_duration: float = DEFAULT_RF_DURATION_S,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: float = 180.0,
    n_readout: int = 1000,
    dwell: float = 100e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    tx_exc_phase_deg: float = 0.0,
    tx_ref_phase_deg: float = 0.0,
) -> pp.Sequence:
    """Center refocusing at TE/2 and the ADC at TE after the excitation center.

    Times are in seconds, frequency offsets in Hz and angles in degrees.
    Doubling the refocusing pulse preserves its angle and center at TE/2.
    The prescribed excitation and refocusing phases apply to every scan.
    Dummy scans retain the RF pulses and timing without ADC. Acquired scans
    use zero ADC phase. Static shims are controller settings.
    """
    if not isinstance(double_refocus_duration, (bool, np.bool_)):
        raise ValueError("Double refocusing duration must be a Boolean.")
    refocusing_duration = 2 * rf_duration if double_refocus_duration else rf_duration
    return _build_spin_echo(
        system=system, te=te, tr=tr, rf_duration=rf_duration, refocusing_duration=refocusing_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg, n_readout=n_readout, dwell=dwell,
        n_scans=n_scans, n_dummies=n_dummies, freq_offset=freq_offset,
        tx_exc_phase_deg=tx_exc_phase_deg, tx_ref_phase_deg=tx_ref_phase_deg,
    )


def _build_spin_echo(
    *,
    system: pp.Opts,
    te: float,
    tr: float,
    rf_duration: float,
    refocusing_duration: float,
    flip_exc_deg: float,
    flip_ref_deg: float,
    n_readout: int,
    dwell: float,
    n_scans: int,
    n_dummies: int,
    freq_offset: float,
    tx_exc_phase_deg: float,
    tx_ref_phase_deg: float,
) -> pp.Sequence:
    for name, count, minimum in (
        ("n_readout", n_readout, 1), ("n_scans", n_scans, 1), ("n_dummies", n_dummies, 0),
    ):
        if (not isinstance(count, (int, np.integer))
                or isinstance(count, (bool, np.bool_)) or count < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    scalars = (te, tr, rf_duration, refocusing_duration, dwell, flip_exc_deg, flip_ref_deg,
               freq_offset, tx_exc_phase_deg, tx_ref_phase_deg)
    if not np.all(np.isfinite(scalars)) or min(te, tr, rf_duration, refocusing_duration, dwell) <= 0:
        raise ValueError("Times must be positive and timing, angles and frequency must be finite.")
    for name, duration in (("Excitation RF duration", rf_duration),
                           ("Refocusing RF duration", refocusing_duration)):
        steps = duration / system.rf_raster_time
        if not np.isclose(steps, round(steps), rtol=0, atol=1e-6):
            raise ValueError(f"{name} must fit the RF raster.")

    excitation = pp.make_block_pulse(
        np.deg2rad(flip_exc_deg), duration=rf_duration, delay=system.rf_dead_time,
        freq_offset=freq_offset, phase_offset=np.deg2rad(tx_exc_phase_deg),
        system=system, use="excitation",
    )
    refocusing = pp.make_block_pulse(
        np.deg2rad(flip_ref_deg), duration=refocusing_duration, delay=system.rf_dead_time,
        freq_offset=freq_offset, phase_offset=np.deg2rad(tx_ref_phase_deg),
        system=system, use="refocusing",
    )
    adc = pp.make_adc(n_readout, dwell=dwell, delay=system.adc_dead_time,
                      freq_offset=freq_offset, phase_offset=0.0, system=system)
    exc_duration = pp.calc_duration(excitation)
    ref_duration = pp.calc_duration(refocusing)
    adc_duration = pp.calc_duration(adc)
    exc_center = excitation.delay + rf_duration / 2
    ref_center = refocusing.delay + refocusing_duration / 2
    adc_center = adc.delay + n_readout * dwell / 2
    preparation_time = 100e-6

    delay_ref = te / 2 + exc_center - exc_duration - ref_center
    delay_adc = te / 2 + ref_center - ref_duration - adc_center
    shot_duration = preparation_time + exc_duration + delay_ref + ref_duration + delay_adc + adc_duration
    delay_tr = tr - shot_duration
    if min(delay_ref, delay_adc, delay_tr) < 0:
        if refocusing_duration != rf_duration and min(delay_ref, delay_adc) < 0:
            raise ValueError("TE is too short for the RF and ADC durations. Increase TE or shorten RF duration.")
        raise ValueError("TE/TR too short for RF, ADC and system dead times.")

    sequence = pp.Sequence(system)
    for scan in range(-n_dummies, n_scans):
        sequence.add_block(pp.make_delay(preparation_time))
        sequence.add_block(excitation)
        if delay_ref > 0:
            sequence.add_block(pp.make_delay(delay_ref))
        sequence.add_block(refocusing)
        if delay_adc > 0:
            sequence.add_block(pp.make_delay(delay_adc))
        sequence.add_block(pp.make_delay(adc_duration) if scan < 0 else adc)
        if delay_tr > 0:
            sequence.add_block(pp.make_delay(delay_tr))

    for name, value in {
        "Name": "spin_echo", "TE": te, "TR": tr, "ReadoutSamples": n_readout,
        "DwellTime": dwell, "Scans": n_scans, "Dummies": n_dummies,
        "RFDuration": rf_duration, "ADCShift": 0.0, "ShimMode": "AcquisitionOffsets",
    }.items():
        sequence.set_definition(name, value)
    if refocusing_duration != rf_duration:
        sequence.set_definition("RFRefocusingDuration", refocusing_duration)
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


@dataclass(frozen=True)
class SpinEchoAnalysis:
    time_s: NDArray[np.float64]
    average: NDArray[np.complexfloating]
    frequency_hz: NDArray[np.float64]
    spectrum: NDArray[np.complexfloating]
    echo_peak: float


def analyze_spin_echo(windows: ArrayLike, *, dwell_s: float) -> SpinEchoAnalysis:
    """Average complex scans and measure the largest magnitude in the ADC window."""
    samples = np.asarray(windows)
    if (samples.ndim != 2 or min(samples.shape) == 0 or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex windows in nonempty [scan, sample] order.")
    if not np.isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("Effective dwell must be finite and positive.")
    average = samples.mean(axis=0)
    time_s = (np.arange(average.size) + 0.5) * dwell_s
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(average.size, dwell_s))
    spectrum = np.fft.fftshift(np.fft.fft(average))
    peak = float(np.max(np.abs(average)))
    if not np.isfinite(peak):
        raise ValueError("Echo peak must be finite.")
    return SpinEchoAnalysis(time_s, average, frequency_hz, spectrum, peak)
