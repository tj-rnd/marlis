"""Acquire and fit a nonselective Cartesian multi-echo spin-echo series."""

from dataclasses import dataclass
from inspect import signature

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp
from scipy.optimize.elementwise import find_minimum

from sequences.rare.rare import RareTrPlan, _plan_cartesian_trs
from sequences.rare.sampling import rare_sampling


DEFAULT_T2_THRESHOLD_FRACTION = 0.03
DEFAULT_T2_NOISE_MULTIPLIER = 3.0


@dataclass(frozen=True)
class MesePlan:
    sequence: pp.Sequence
    mask: NDArray[np.bool_]
    window_order: NDArray[np.int_]
    echo_times_s: tuple[float, ...]


def _mese_sampling(n_ph1, n_ph2, etl, order, elliptical, partial_fourier, custom_mask):
    mask, lines = rare_sampling(n_ph1, n_ph2, 1, order, elliptical, partial_fourier, custom_mask)
    return mask, np.repeat(lines, etl, axis=1)


def plan_mese_trs(
    *,
    system: pp.Opts,
    echo_spacing: float = 12e-3,
    tr: float = 500e-3,
    fov: tuple[float, float, float] = (0.2, 0.2, 0.2),
    n_readout: int = 96,
    n_ph1: int = 64,
    n_ph2: int = 1,
    dwell: float = 25e-6,
    etl: int = 12,
    n_averages: int = 1,
    n_dummies: int = 5,
    n_noise: int = 1,
    axes: str = "yzx",
    rf_duration: float = 200e-6,
    double_refocus_duration: bool = False,
    flip_exc_deg: float = 90.0,
    flip_ref_deg: float = 180.0,
    order: str = "in-out",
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
    """Plan one complete echo train at each selected phase-encoding point.

    Times are in seconds, FOV in metres, frequency in Hz and angles in degrees.
    Every echo uses the same sampling mask and refocusing flip angle.
    Double refocusing duration preserves the flip angle and echo spacing.
    """
    if not isinstance(etl, (int, np.integer)) or isinstance(etl, (bool, np.bool_)) or etl < 3:
        raise ValueError("MESE needs at least three echoes per train.")
    angle = np.asarray(flip_ref_deg)
    if angle.ndim != 0:
        raise ValueError("MESE requires the same refocusing flip angle for every echo.")
    return _plan_cartesian_trs(
        sequence_name="mese", sampling=_mese_sampling, system=system,
        echo_spacing=echo_spacing, tr=tr, fov=fov, n_readout=n_readout,
        n_ph1=n_ph1, n_ph2=n_ph2, dwell=dwell, etl=etl, n_averages=n_averages,
        n_dummies=n_dummies, n_noise=n_noise, axes=axes, rf_duration=rf_duration,
        double_refocus_duration=double_refocus_duration,
        flip_exc_deg=flip_exc_deg, flip_ref_deg=flip_ref_deg, inversion_time=None,
        inversion_spoiler_flattop=None, flip_inv_deg=180.0, order=order,
        elliptical=elliptical, partial_fourier=partial_fourier, custom_mask=custom_mask,
        grad_ramp_time=grad_ramp_time, pe_flattop=pe_flattop,
        readout_correction_s=readout_correction_s, freq_offset=freq_offset,
        rf_exc_phase_deg=rf_exc_phase_deg, rf_ref_phase_deg=rf_ref_phase_deg,
    )


def _echo_times_s(repetition: pp.Sequence) -> tuple[float, ...]:
    elapsed = 0.0
    excitation_center = None
    times = []
    for index, duration in repetition.block_durations.items():
        block = repetition.get_block(index)
        if block.rf is not None and block.rf.use == "excitation":
            excitation_center = elapsed + block.rf.delay + block.rf.center
        if block.adc is not None:
            adc = block.adc
            center = elapsed + adc.delay + adc.num_samples * adc.dwell / 2
            times.append(float(center - excitation_center))
        elapsed += duration
    return tuple(times)


def build_mese(**parameters) -> MesePlan:
    """Return a Pulseq program, phase mask, measured timings and ADC mapping.

    Window order columns are kind, average, ph2, ph1 and zero-based echo.
    Kind 0 marks noise, 1 a dummy and 2 an imaging window. Noise has echo -1.
    """
    tr_plan = plan_mese_trs(**parameters)
    echo_times = _echo_times_s(tr_plan.build_tr(0))
    cartesian = tr_plan._assemble()
    order = cartesian.window_order
    n_noise = tr_plan.definitions["NoiseWindows"]
    echoes = (np.arange(len(order)) - n_noise) % len(echo_times)
    echoes[:n_noise] = -1
    window_order = np.column_stack((order, echoes))
    window_order.setflags(write=False)
    cartesian.sequence.set_definition("EchoTimes", echo_times)
    return MesePlan(cartesian.sequence, cartesian.mask, window_order, echo_times)


build_mese.__signature__ = signature(plan_mese_trs).replace(return_annotation=MesePlan)


def fit_t2_map(
    images: ArrayLike, echo_times_s: ArrayLike, *, noise_sigma: float | None = None,
    threshold_fraction: float = DEFAULT_T2_THRESHOLD_FRACTION,
    noise_multiplier: float = DEFAULT_T2_NOISE_MULTIPLIER,
) -> NDArray[np.float64]:
    """Fit S(TE) = S0 exp(-TE / T2) to magnitudes and return T2 in seconds.

    Images are ordered [echo, ...]. Nonfinite voxels, low early signal and
    fits outside the resolvable range are NaN. A supplied noise standard
    deviation is per quadrature in reconstructed image units. Echoes from the
    first observation below the specified multiple of sigma onward are omitted,
    keeping at least three usable echoes per voxel. Without a noise estimate,
    the initial magnitude mask uses a fraction of the first echo's peak and
    the fit uses the whole train.
    """
    data = np.asarray(images)
    te = np.asarray(echo_times_s, dtype=float)
    if (data.ndim < 2 or not data.size or not np.issubdtype(data.dtype, np.number)
            or te.shape != (len(data),) or len(te) < 3 or not np.all(np.isfinite(te))
            or te[0] <= 0 or np.any(np.diff(te) <= 0)):
        raise ValueError("Supply numeric images and at least three positive, increasing echo times.")
    if noise_sigma is not None and (not np.isfinite(noise_sigma) or noise_sigma < 0):
        raise ValueError("Noise standard deviation must be finite and nonnegative.")
    if not np.isfinite(threshold_fraction) or not 0 <= threshold_fraction < 1:
        raise ValueError("T2 first-echo threshold fraction must be in [0, 1).")
    if not np.isfinite(noise_multiplier) or noise_multiplier < 0:
        raise ValueError("T2 noise multiplier must be finite and nonnegative.")

    numeric = data.astype(np.result_type(data.dtype, np.float32), copy=False)
    magnitudes = np.abs(numeric).reshape(len(te), -1).T
    finite = np.all(np.isfinite(magnitudes), axis=1)
    peak = np.max(magnitudes[finite, 0], initial=0)
    threshold = noise_multiplier * noise_sigma if noise_sigma is not None else threshold_fraction * peak
    candidates = np.flatnonzero(finite & (magnitudes[:, 0] > threshold))
    result = np.full(magnitudes.shape[0], np.nan)
    if not len(candidates):
        return result.reshape(data.shape[1:])

    times = te - te[0]
    # Subtracting the first TE just changes the amplitude parameter.
    # Start with a broad logarithmic bracket, then minimize the exact loss.
    log_grid = np.linspace(np.log(np.min(np.diff(te)) / 20), np.log(100 * times[-1]), 49)
    basis_grid = np.exp(-times / np.exp(log_grid[:, None]))
    for offset in range(0, len(candidates), 8192):
        voxels = candidates[offset:offset + 8192]
        measurements = magnitudes[voxels].astype(float)
        weights = np.ones_like(measurements, dtype=bool)
        if noise_sigma:
            weights = np.logical_and.accumulate(measurements >= threshold, axis=1)
        measurements = measurements * weights
        # The optimal amplitude for any trial T2 is (y.e) / (e.e).
        # Maximizing this projection is equivalent to minimizing SSE.
        correlation = measurements @ basis_grid.T
        power = weights @ (basis_grid.T ** 2)
        best = np.argmax(correlation ** 2 / power, axis=1)
        valid = np.flatnonzero((weights.sum(axis=1) >= 3) & (best > 0) & (best < len(log_grid) - 1))
        if not len(valid):
            continue

        def loss(log_t2, row):
            basis = np.exp(-times / np.exp(log_t2[:, None])) * weights[row]
            signal = measurements[row]
            amplitude = np.sum(signal * basis, axis=1) / np.sum(basis ** 2, axis=1)
            return np.sum((signal - amplitude[:, None] * basis) ** 2, axis=1)

        middle = best[valid]
        optimum = find_minimum(
            loss, (log_grid[middle - 1], log_grid[middle], log_grid[middle + 1]),
            args=(valid,), tolerances={"xatol": 1e-7},
        )
        result[voxels[valid[optimum.success]]] = np.exp(optimum.x[optimum.success])
    return result.reshape(data.shape[1:])
