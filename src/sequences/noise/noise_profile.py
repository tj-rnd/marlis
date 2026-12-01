"""Estimate a receiver noise profile from repeated ADC-only windows."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from .noise import _noise_windows_uv, build_noise


def build_noise_profile(
    *,
    system: pp.Opts,
    tr: float = 10e-3,
    n_readout: int = 256,
    dwell: float = 20e-6,
    n_scans: int = 1000,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build repeated noise windows with the calibration defaults."""
    if n_scans < 2:
        raise ValueError("Noise profile requires at least two scans.")
    sequence = build_noise(system=system, tr=tr, n_readout=n_readout, dwell=dwell,
                           n_scans=n_scans, freq_offset=freq_offset)
    sequence.set_definition("Name", "noise_profile")
    return sequence


@dataclass(frozen=True)
class NoiseProfileAnalysis:
    frequency_hz: NDArray[np.float64]
    profile_uv: NDArray[np.float64]
    fitted_uv: NDArray[np.float64]
    coefficients: NDArray[np.float64]
    peak_offset_hz: float
    bandwidth_hz: float


def analyze_noise_profile(
    windows: ArrayLike,
    *,
    dwell_s: float,
    sample_to_uv: float,
    fit_order: int = 15,
) -> NoiseProfileAnalysis:
    """Fit per-bin complex spectral scatter across windows.

    The FFT is unnormalized and the standard deviation uses ddof=0.
    Polynomial coefficients descend in power and act on frequency in kHz.
    Peak offset is relative to the receiver center frequency.
    """
    samples = _noise_windows_uv(windows, dwell_s, sample_to_uv)
    if samples.shape[0] < 2:
        raise ValueError("Noise profile requires at least two windows.")
    count = samples.shape[-1]
    if (not isinstance(fit_order, (int, np.integer))
            or isinstance(fit_order, (bool, np.bool_)) or not 0 <= fit_order < count):
        raise ValueError("Fit order must be a nonnegative integer below the sample count.")

    centered = np.fft.fftshift(samples, axes=-1)
    spectra = np.fft.fftshift(np.fft.fft(centered, axis=-1), axes=-1)
    profile = np.std(spectra, axis=0)
    frequency_khz = np.fft.fftshift(np.fft.fftfreq(count, dwell_s)) / 1e3
    coefficients = np.polyfit(frequency_khz, profile, fit_order)
    fitted = np.polyval(coefficients, frequency_khz)
    frequency_hz = frequency_khz * 1e3
    peak_offset_hz = float(frequency_hz[np.argmax(fitted)])
    return NoiseProfileAnalysis(frequency_hz, profile, fitted, coefficients,
                                    peak_offset_hz, 1 / dwell_s)
