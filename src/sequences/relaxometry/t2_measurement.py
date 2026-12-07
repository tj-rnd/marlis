"""Measure an apparent transverse relaxation time from an unencoded echo train."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.optimize import least_squares

from ..rare.rare_echo_train import build_rare_echo_train


def build_t2_measurement(
    *,
    system: pp.Opts,
    echo_spacing: float = 20e-3,
    tr: float = 2.5,
    etl: int = 100,
    n_repetitions: int = 1,
    n_dummies: int = 0,
    n_readout: int = 120,
    dwell: float = 10e-6,
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: ArrayLike = 180.0,
    rf_exc_phase_deg: float = 0.0,
    rf_ref_phase_deg: ArrayLike = 90.0,
    freq_offset: float = 0.0,
) -> pp.Sequence:
    """Build gradient-free echo trains, with nominal CPMG phases by default.

    RF angles and phases are in degrees. The refocusing angle and phase
    each accept one value or one per echo. Dummy repetitions contain ADC
    windows and precede the measured repetitions.
    """
    if (not isinstance(etl, (int, np.integer)) or isinstance(etl, (bool, np.bool_)) or etl < 3):
        raise ValueError("A T2 measurement requires at least three echoes per train.")

    sequence = build_rare_echo_train(
        system=system, echo_spacing=echo_spacing, tr=tr, etl=etl,
        n_repetitions=n_repetitions, n_dummies=n_dummies, n_readout=n_readout, dwell=dwell,
        use_read_gradient=False, rf_duration=rf_duration, double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg,
        flip_ref_deg=flip_ref_deg, rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg,
        freq_offset=freq_offset,
    )
    for name, value in {
        "Name": "t2_measurement", "Scans": n_repetitions, "Duration": sequence.duration()[0],
        "ADCShift": 0.0, "ShimMode": "AcquisitionOffsets",
    }.items():
        sequence.set_definition(name, value)
    return sequence


@dataclass(frozen=True)
class T2MeasurementFit:
    center_complex: NDArray[np.complexfloating]
    magnitude: NDArray[np.floating]
    relaxation_s: float | None
    fit_times_s: NDArray[np.float64]
    fitted: NDArray[np.float64]
    residual_rms: float | None


def fit_t2_measurement(
    times_s: ArrayLike,
    data: ArrayLike,
    *,
    center_samples: int = 5,
    first_echo: int = 1,
    last_echo: int | None = None,
) -> T2MeasurementFit:
    """Fit the magnitude of the central complex mean for one repetition.

    Data has axes [echo, sample]. The selected echo range is one-based
    and inclusive. A nondecaying train has no fitted relaxation time.
    """
    times = np.asarray(times_s, dtype=float)
    samples = np.asarray(data)
    if (samples.ndim != 2 or not samples.size or not np.iscomplexobj(samples)
            or not np.isfinite(samples).all()):
        raise ValueError("Supply finite complex samples with axes [echo, sample].")
    n_echoes, n_readout = samples.shape
    if (times.shape != (n_echoes,) or not np.isfinite(times).all()
            or np.any(times <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError("Supply one increasing positive echo time per window.")
    if type(center_samples) is not int or not 1 <= center_samples <= n_readout:
        raise ValueError("Centre samples must be an integer within the ADC readout.")
    last_echo = n_echoes if last_echo is None else last_echo
    if (type(first_echo) is not int or type(last_echo) is not int
            or not 1 <= first_echo <= last_echo <= n_echoes or last_echo - first_echo < 2):
        raise ValueError("Select an inclusive range of at least three echoes.")

    start = (n_readout - center_samples) // 2
    center = samples[:, start:start + center_samples].mean(axis=-1, dtype=np.complex128)
    magnitude = np.abs(center)
    selected = slice(first_echo - 1, last_echo)
    fit_times = times[selected]
    signal = magnitude[selected]
    scale = float(signal.max())
    start_time = fit_times[0]
    duration = fit_times[-1] - start_time
    points = (fit_times - start_time) / duration
    unavailable = T2MeasurementFit(center, magnitude, None, np.empty(0), np.empty(0), None)
    if scale == 0:
        return unavailable

    normalized = signal / scale
    if np.ptp(normalized) <= 1e-6 or np.dot(points - points.mean(), normalized) >= 0:
        return unavailable

    def residual(parameters):
        amplitude, rate = parameters
        return amplitude * np.exp(-rate * points) - normalized

    fit = least_squares(residual, x0=(1.0, 1.0), bounds=(0, np.inf))
    amplitude, rate = fit.x
    if not fit.success or amplitude == 0 or rate <= 1e-8:
        return unavailable

    t2_s = float(duration / rate)
    curve_times = np.linspace(start_time, fit_times[-1], 200)
    curve = scale * amplitude * np.exp(-(curve_times - start_time) / t2_s)
    residual_rms = float(scale * np.sqrt(np.mean(fit.fun ** 2)))
    return T2MeasurementFit(center, magnitude, t2_s, curve_times, curve, residual_rms)
