"""Build and analyze an ADC-only receiver noise measurement."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp


def build_noise(
    *,
    system: pp.Opts,
    tr: float = 100e-3,
    n_readout: int = 1024,
    dwell: float = 50e-6,
    n_scans: int = 1,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build periodic ADC windows. Times are in seconds and offset is in Hz."""
    for name, count in (("n_readout", n_readout), ("n_scans", n_scans)):
        if (not isinstance(count, (int, np.integer))
                or isinstance(count, (bool, np.bool_)) or count < 1):
            raise ValueError(f"{name} must be a positive integer.")
    if not np.all(np.isfinite((tr, dwell, freq_offset))) or min(tr, dwell) <= 0:
        raise ValueError("TR and dwell must be positive and all timing and frequency inputs finite.")

    sequence = pp.Sequence(system)
    adc = pp.make_adc(n_readout, dwell=dwell, delay=system.adc_dead_time,
                      freq_offset=freq_offset, system=system)
    preparation_time = 1e-3
    delay_to_next_scan = tr - preparation_time - pp.calc_duration(adc)
    if delay_to_next_scan < 0:
        raise ValueError("TR is too short for the preparation delay and ADC.")
    for _ in range(n_scans):
        sequence.add_block(pp.make_delay(preparation_time))
        sequence.add_block(adc)
        if delay_to_next_scan > 0:
            sequence.add_block(pp.make_delay(delay_to_next_scan))

    for name, value in {
        "Name": "noise",
        "TR": tr,
        "InitialDelay": preparation_time,
        "ReadoutSamples": n_readout,
        "DwellTime": dwell,
        "Scans": n_scans,
    }.items():
        sequence.set_definition(name, value)
    valid, errors = sequence.check_timing()
    if not valid:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    return sequence


def _noise_windows_uv(windows: ArrayLike, dwell_s: float, sample_to_uv: float) -> NDArray:
    samples = np.asarray(windows)
    if (samples.ndim != 2 or min(samples.shape) == 0 or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex samples in nonempty [scan, sample] order.")
    if not np.all(np.isfinite((dwell_s, sample_to_uv))) or min(dwell_s, sample_to_uv) <= 0:
        raise ValueError("Effective dwell and sample conversion to µV must be positive and finite.")
    samples_uv = samples * sample_to_uv
    if not np.all(np.isfinite(samples_uv)):
        raise ValueError("Sample conversion to µV produced nonfinite values.")
    return samples_uv


DEFAULT_LNA_GAIN_DB = 36.0


@dataclass(frozen=True)
class NoiseAnalysis:
    time_s: NDArray[np.float64]
    frequency_hz: NDArray[np.float64]
    samples_uv: NDArray[np.complexfloating]
    magnitude_spectra_uv: NDArray[np.float64]
    twice_real_std_uv: NDArray[np.float64]
    johnson_uv: float
    noise_to_johnson: NDArray[np.float64]


def analyze_noise(
    windows: ArrayLike,
    *,
    dwell_s: float,
    sample_to_uv: float,
    temperature_k: float = 293.0,
    resistance_ohm: float = 50.0,
    lna_gain_db: float = DEFAULT_LNA_GAIN_DB,
) -> NoiseAnalysis:
    """Compute per-window spectra and compare the reference statistic to Johnson noise.

    Supply the effective dwell in seconds and a receiver-provided conversion
    to µV. The reference statistic is twice the real-channel standard
    deviation. The spectrum is the unnormalized FFT magnitude.
    """
    samples = _noise_windows_uv(windows, dwell_s, sample_to_uv)
    if (not np.all(np.isfinite((temperature_k, resistance_ohm, lna_gain_db)))
            or min(temperature_k, resistance_ohm) <= 0):
        raise ValueError("Temperature and resistance must be positive and all reference inputs finite.")

    count = samples.shape[-1]
    time_s = (np.arange(count) + 0.5) * dwell_s
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(count, dwell_s))
    spectra = np.abs(np.fft.fftshift(np.fft.fft(samples, axis=-1), axes=-1))
    statistic_uv = 2 * np.std(samples.real, axis=-1)
    johnson_uv = float(np.sqrt(1.38e-23 * temperature_k * resistance_ohm / dwell_s)
                       * 1e6 * np.power(10.0, lna_gain_db / 20))
    if not np.isfinite(johnson_uv) or johnson_uv <= 0:
        raise ValueError("Johnson reference must be finite and positive.")
    return NoiseAnalysis(time_s, frequency_hz, samples, spectra, statistic_uv,
                         johnson_uv, statistic_uv / johnson_uv)
