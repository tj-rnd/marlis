"""Build the two RF-to-ADC delays for single point double shot imaging."""

from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from math import ceil, isclose
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray
import pypulseq as pp


_LEAD_IN_S = 1e-3


def _spds_mask_planes(matrix_xyz):
    x_squared, y_squared, z_squared = (
        np.square(2 * (np.arange(count) - count // 2) / count) for count in matrix_xyz
    )
    xy_squared = y_squared[:, None] + x_squared[None, :]
    return (xy_squared + z <= 1 + 1e-12 for z in z_squared)


@lru_cache(maxsize=16)
def _spds_point_count(matrix_xyz: tuple[int, int, int]) -> int:
    return sum(int(np.count_nonzero(plane)) for plane in _spds_mask_planes(matrix_xyz))


def estimate_spds_scan_time(matrix_xyz: tuple[int, int, int], *, tr: float,
                            n_scans: int, n_dummies: int) -> float:
    """Return the nominal durations of both Pulseq acquisitions in seconds."""
    points = _spds_point_count(matrix_xyz)
    return 2 * ((points * n_scans + n_dummies) * tr + _LEAD_IN_S)


@dataclass(frozen=True)
class SpdsPlan:
    sequences: tuple[pp.Sequence, pp.Sequence]
    matrix_xyz: tuple[int, int, int]
    fov_m: tuple[float, float, float]
    delays_s: tuple[float, float]
    gamma_hz_per_t: float
    indices_zyx: NDArray[np.int_]
    kspace_xyz: NDArray[np.float64]
    n_scans: int
    dwell_s: float
    freq_offset: float


@dataclass(frozen=True)
class _SpdsTiming:
    adc: SimpleNamespace
    delay_s: float
    flat_time: float


@dataclass(frozen=True)
class SpdsTrPlan:
    """Keep the sampling order and emit one point or RF-only dummy on demand."""

    matrix_xyz: tuple[int, int, int]
    fov_m: tuple[float, float, float]
    indices_zyx: NDArray[np.int_]
    kspace_xyz: NDArray[np.float64]
    n_scans: int
    n_dummies: int
    dwell_s: float
    freq_offset: float
    _system: pp.Opts
    _rf: SimpleNamespace
    _shot_duration: SimpleNamespace
    _grad_ramp_time: float
    _timings: tuple[_SpdsTiming, _SpdsTiming]

    @property
    def point_count(self) -> int:
        return len(self.indices_zyx)

    @property
    def delays_s(self) -> tuple[float, float]:
        first, second = self._timings
        return first.delay_s, second.delay_s

    def _point_gradients(self, timing: _SpdsTiming, point: NDArray[np.float64]) -> tuple[SimpleNamespace, ...]:
        return tuple(pp.make_trapezoid(
            channel, amplitude=float(amplitude), rise_time=self._grad_ramp_time,
            flat_time=timing.flat_time, fall_time=self._grad_ramp_time, system=self._system,
        ) for channel, amplitude in zip("xyz", point / timing.delay_s, strict=True) if amplitude != 0)

    def _append_tr(
        self, sequence: pp.Sequence, timing: _SpdsTiming,
        gradients: tuple[SimpleNamespace, ...] | None = None,
    ) -> None:
        if gradients is None:
            sequence.add_block(self._rf, self._shot_duration)
        else:
            sequence.add_block(self._rf, timing.adc, *gradients, self._shot_duration)

    def build_tr(self, delay_index: int, index: int, *, dummy: bool = False) -> pp.Sequence:
        """Build one TR at delay A or B, indexed from zero within its type."""
        count = self.n_dummies if dummy else self.point_count
        if (not isinstance(delay_index, (int, np.integer)) or isinstance(delay_index, (bool, np.bool_))
                or not 0 <= delay_index < len(self._timings)
                or not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
                or not 0 <= index < count):
            raise ValueError("SPDS TR index is outside the selected range.")
        timing = self._timings[delay_index]
        gradients = None if dummy else self._point_gradients(timing, self.kspace_xyz[index])
        sequence = pp.Sequence(self._system)
        self._append_tr(sequence, timing, gradients)
        _check_timing(sequence)
        return sequence

    def _assemble(self) -> SpdsPlan:
        lead = pp.make_delay(_ceil_raster(_LEAD_IN_S, self._system.block_duration_raster))
        sequences = []
        for index, timing in enumerate(self._timings):
            sequence = pp.Sequence(self._system)
            sequence.add_block(lead)
            for _ in range(self.n_dummies):
                self._append_tr(sequence, timing)
            point_blocks = [self._point_gradients(timing, point) for point in self.kspace_xyz]
            for _ in range(self.n_scans):
                for gradients in point_blocks:
                    self._append_tr(sequence, timing, gradients)
            _check_timing(sequence)
            for key, value in {
                "Name": "spds",
                "Shot": index,
                "Matrix": self.matrix_xyz,
                "FOV": self.fov_m,
                "RFToSampleTime": timing.delay_s,
                "FrequencyOffset": self.freq_offset,
                "DwellTime": self.dwell_s,
                "TR": self._shot_duration.delay,
                "Scans": self.n_scans,
                "DummyPulses": self.n_dummies,
                "ADCShift": 0.0,
                "Axes": "xyz",
                "ReadoutSamples": 2,
            }.items():
                sequence.set_definition(key, value)
            sequences.append(sequence)
        return SpdsPlan(tuple(sequences), self.matrix_xyz, tuple(map(float, self.fov_m)), self.delays_s,
                        float(self._system.gamma), self.indices_zyx, self.kspace_xyz,
                        self.n_scans, self.dwell_s, self.freq_offset)


def _raster_aligned(value, raster, name):
    ticks = value / raster
    if not isclose(ticks, round(ticks), rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"{name} must be a multiple of its Pulseq raster.")


def _ceil_raster(value, raster):
    return ceil(value / raster - 1e-9) * raster


def _check_timing(sequence):
    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"SPDS Pulseq timing check failed: {errors}")


def plan_spds_trs(
    *,
    system: pp.Opts,
    n_x: int = 16,
    n_y: int = 16,
    n_z: int = 1,
    fov_m: tuple[float, float, float] = (0.24, 0.24, 0.24),
    delay_a_s: float = 350e-6,
    delay_b_s: float = 450e-6,
    tr: float = 30e-3,
    rf_duration: float = 20e-6,
    flip_deg: float = 10.0,
    dwell: float = 20e-6,
    n_scans: int = 1,
    n_dummies: int = 5,
    grad_ramp_time: float = 400e-6,
    plateau_guard_s: float = 300e-6,
    freq_offset: float = 0.0,
) -> SpdsTrPlan:
    """Plan two delay variants with identical nominal first-sample k-space coordinates.

    Delays run from the RF center to the first ADC sample center. One
    Cartesian point is used per RF pulse. The ADC returns a second sample
    to support controllers whose receiver requires even window lengths.
    The encoding plateau spans excitation and reception. Acquisition
    order is scan, phase Z, phase Y, phase X within an ellipsoidal mask.
    A singleton Z dimension gives a projection without slice selection.
    """
    matrix = (n_x, n_y, n_z)
    for name, value, minimum in (
        ("n_x", n_x, 2), ("n_y", n_y, 2), ("n_z", n_z, 1),
        ("n_scans", n_scans, 1), ("n_dummies", n_dummies, 0),
    ):
        if (not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_)) or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    fov = np.asarray(fov_m, dtype=float)
    if fov.shape != (3,) or not np.all(np.isfinite(fov) & (fov > 0)):
        raise ValueError("Supply positive, finite FOVs in physical XYZ.")
    distances = (tr, rf_duration, dwell, grad_ramp_time, delay_a_s, delay_b_s, plateau_guard_s)
    if not np.all(np.isfinite((*distances, flip_deg, freq_offset, system.gamma))) or min(distances[:-1]) <= 0:
        raise ValueError("SPDS requires finite inputs and positive timing values.")
    if not 0 < flip_deg <= 180 or plateau_guard_s < 0 or system.gamma <= 0:
        raise ValueError("Supply a positive flip angle up to 180 degrees and a nonnegative plateau guard.")
    if delay_b_s <= delay_a_s:
        raise ValueError("The second RF-to-sample delay must exceed the first.")
    for value, raster, name in (
        (tr, system.block_duration_raster, "TR"),
        (rf_duration, system.rf_raster_time, "RF duration"),
        (grad_ramp_time, system.grad_raster_time, "Gradient ramp"),
        (dwell, system.adc_raster_time, "Dwell"),
    ):
        _raster_aligned(value, raster, name)

    indices_zyx = np.argwhere(np.stack(tuple(_spds_mask_planes(matrix))))
    kspace_xyz = (indices_zyx[:, ::-1] - np.asarray(matrix) // 2) / fov

    rf_delay = _ceil_raster(max(grad_ramp_time + plateau_guard_s, system.rf_dead_time), system.rf_raster_time)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg), duration=rf_duration, delay=rf_delay,
        freq_offset=freq_offset, use="excitation", system=system,
    )
    rf_center = rf.delay + rf.center
    shots = pp.make_delay(tr)
    timings = []
    for delay in (delay_a_s, delay_b_s):
        adc_delay = rf_center + delay - dwell / 2
        _raster_aligned(adc_delay, system.rf_raster_time, "ADC start")
        adc_delay = round(adc_delay / system.rf_raster_time) * system.rf_raster_time
        if adc_delay < rf.delay + rf.shape_dur + system.rf_ringdown_time or adc_delay < system.adc_dead_time:
            raise ValueError("The RF-to-sample delay is too short for RF and ADC timing.")
        adc = pp.make_adc(2, dwell=dwell, delay=adc_delay, freq_offset=freq_offset, system=system)
        delay = adc.delay + dwell / 2 - rf_center
        plateau_end = _ceil_raster(pp.calc_duration(adc) + plateau_guard_s, system.grad_raster_time)
        flat_time = plateau_end - grad_ramp_time
        if plateau_end + grad_ramp_time > tr + 1e-12:
            raise ValueError("TR is too short for the RF, readout and encoding gradient.")
        timings.append(_SpdsTiming(adc, delay, flat_time))
    return SpdsTrPlan(matrix, tuple(fov), indices_zyx, kspace_xyz, n_scans, n_dummies, dwell,
                      freq_offset, system, rf, shots, grad_ramp_time, tuple(timings))


def build_spds(**parameters) -> SpdsPlan:
    """Build both complete SPDS acquisitions from their shared TR plan."""
    return plan_spds_trs(**parameters)._assemble()


build_spds.__signature__ = signature(plan_spds_trs).replace(return_annotation=SpdsPlan)
