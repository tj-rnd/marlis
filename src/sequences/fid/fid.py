"""FID sequence and analysis."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pypulseq as pp


def build_fid(
    *,
    system: pp.Opts,
    tr: float = 100e-3,
    rf_duration: float = 200e-6,
    flip_angle_deg: float = 90.0,
    acq_delay: float = 2e-3,
    n_readout: int = 1024,
    dwell: float = 50e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    tx_phase_deg: float = 0.0,
) -> pp.Sequence:
    """Build a timed FID using the caller's Pulseq hardware limits.

    Times are in seconds, frequency offsets in Hz, and angles in degrees.
    ``acq_delay`` runs from the end of the RF pulse to the ADC window start.
    Each acquired scan has one ADC window. Dummy scans repeat the full TR
    without ADC. ``tx_phase_deg`` sets the same RF phase for all scans,
    including dummy scans. Every ADC window has zero phase offset.
    Each scan includes a fixed 600 µs preparation time before the RF block.
    """
    if not np.isfinite(flip_angle_deg):
        raise ValueError("Flip angle must be finite.")
    if not np.all(np.isfinite((rf_duration, freq_offset, tx_phase_deg))):
        raise ValueError("RF duration, frequency offset and phase must be finite.")
    if rf_duration <= 0:
        raise ValueError("RF duration must be positive.")
    rf_raster_steps = rf_duration / system.rf_raster_time
    if not np.isclose(rf_raster_steps, round(rf_raster_steps), rtol=0, atol=1e-6):
        raise ValueError("RF duration must fit the RF raster.")
    for name, count, minimum in (
        ("n_readout", n_readout, 1),
        ("n_scans", n_scans, 1),
        ("n_dummies", n_dummies, 0),
    ):
        is_integer = isinstance(count, (int, np.integer)) and not isinstance(count, (bool, np.bool_))
        if not is_integer or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.all(np.isfinite((tr, acq_delay, dwell))):
        raise ValueError("TR, acquisition delay and dwell must be finite.")
    if min(tr, dwell) <= 0 or acq_delay < 0:
        raise ValueError("TR and dwell must be positive. Acquisition delay must be nonnegative.")

    rf = pp.make_block_pulse(
        np.deg2rad(flip_angle_deg),
        duration=rf_duration,
        delay=system.rf_dead_time,
        freq_offset=freq_offset,
        phase_offset=np.deg2rad(tx_phase_deg),
        system=system,
        use="excitation",
    )

    sequence = pp.Sequence(system)
    adc = pp.make_adc(
        n_readout, dwell=dwell, delay=system.adc_dead_time,
        freq_offset=freq_offset, phase_offset=0.0, system=system,
    )

    _append_fid_scans(
        sequence, rf, adc, tr=tr, rf_duration=rf_duration, acq_delay=acq_delay,
        n_scans=n_scans, n_dummies=n_dummies,
    )

    for name, value in {
        "Name": "fid",
        "TR": tr,
        "ReadoutSamples": n_readout,
        "DwellTime": dwell,
        "Scans": n_scans,
        "Dummies": n_dummies,
        "RFDuration": rf_duration,
        "AcquisitionDelay": acq_delay,
        "ADCShift": 0.0,
        "ShimMode": "AcquisitionOffsets",
    }.items():
        sequence.set_definition(name, value)

    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


def _append_fid_scans(sequence, rf, adc, *, tr, rf_duration, acq_delay, n_scans, n_dummies):
    """Append a group of FID repetitions with the same excitation."""
    preparation_time = 600e-6
    rf_block_duration = pp.calc_duration(rf)
    adc_block_duration = pp.calc_duration(adc)
    rf_recovery_time = rf_block_duration - rf.delay - rf_duration
    delay_before_adc = acq_delay - rf_recovery_time - adc.delay
    if delay_before_adc < -1e-12:
        raise ValueError("Acquisition delay is too short for RF recovery and ADC dead time.")
    delay_before_adc = max(0.0, delay_before_adc)
    shot_duration = preparation_time + rf_block_duration + delay_before_adc + adc_block_duration
    delay_to_next_scan = tr - shot_duration
    if delay_to_next_scan < 0:
        raise ValueError(f"TR is too short. Minimum TR is {shot_duration * 1e3:.6g} ms.")

    for scan in range(-n_dummies, n_scans):
        sequence.add_block(pp.make_delay(preparation_time))
        sequence.add_block(rf)
        if delay_before_adc > 0:
            sequence.add_block(pp.make_delay(delay_before_adc))
        if scan < 0:
            sequence.add_block(pp.make_delay(adc_block_duration))
        else:
            sequence.add_block(adc)
        if delay_to_next_scan > 0:
            sequence.add_block(pp.make_delay(delay_to_next_scan))


@dataclass(frozen=True)
class FidAnalysis:
    """Complex average and unnormalized FFT with time and frequency axes."""

    time_s: npt.NDArray[np.float64]
    average: npt.NDArray[np.complexfloating]
    frequency_hz: npt.NDArray[np.float64]
    spectrum: npt.NDArray[np.complexfloating]
    fwhm_hz: float


def analyze_fid(windows: npt.ArrayLike, *, dwell_s: float) -> FidAnalysis:
    """Analyze complete, useful complex ADC windows for a single RX channel.

    Shape is [scan, sample]. ``dwell_s`` is the effective sample interval in
    seconds. Time is relative to the useful ADC window start and frequencies
    are offsets from the demodulated signal center. The caller checks window
    identity, expected size and acquisition completion. Call with fewer scans
    for a preview. Signal units come from the receiver. No phase correction,
    filtering, padding or input modification is performed here.
    """
    samples = np.asarray(windows)
    if samples.ndim != 2 or min(samples.shape) == 0 or not np.iscomplexobj(samples):
        raise ValueError("FID input must have nonempty complex axes [scan, sample].")
    if not np.all(np.isfinite(samples)):
        raise ValueError("FID samples must be finite.")
    if not np.isfinite(dwell_s) or dwell_s <= 0:
        raise ValueError("Effective dwell must be finite and positive.")

    time_s, average, frequency_hz, spectrum = _fid_fft(samples, dwell_s)
    fwhm_hz = _spectral_fwhm(frequency_hz, spectrum)
    return FidAnalysis(time_s, average, frequency_hz, spectrum, fwhm_hz)


def _fid_fft(samples: npt.NDArray, dwell_s: float):
    """Average scans and transform samples on the last two axes."""
    average = samples.mean(axis=-2)
    time_s = (np.arange(average.shape[-1]) + 0.5) * dwell_s
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(average.shape[-1], d=dwell_s))
    spectrum = np.fft.fftshift(np.fft.fft(average, axis=-1), axes=-1)
    return time_s, average, frequency_hz, spectrum


def _spectral_fwhm(frequency_hz: npt.NDArray, spectrum: npt.NDArray) -> float:
    """Interpolate the half-height crossings of the largest spectrum peak."""
    magnitude = np.abs(spectrum)
    peak = int(np.argmax(magnitude))
    half = magnitude[peak] / 2
    left = np.flatnonzero(magnitude[:peak] <= half)
    right = np.flatnonzero(magnitude[peak + 1:] <= half) + peak + 1
    if half <= 0 or left.size == 0 or right.size == 0 or not np.all(np.isfinite(magnitude)):
        return float("nan")

    lo, hi = left[-1], right[0]
    f_left = np.interp(half, magnitude[lo:lo + 2], frequency_hz[lo:lo + 2])
    f_right = np.interp(half, magnitude[hi - 1:hi + 1][::-1], frequency_hz[hi - 1:hi + 1][::-1])
    return float(f_right - f_left)
