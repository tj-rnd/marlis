"""Build interleaved single-point AFI and calculate a transmit field magnitude."""

from dataclasses import dataclass
from inspect import signature
from types import SimpleNamespace

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from .spds import _LEAD_IN_S, _ceil_raster, _raster_aligned, _spds_mask_planes, _spds_point_count


_SPOILER_EXTENT_M = (0.22, 0.22, 0.22)


@dataclass(frozen=True)
class SpdsAfiPlan:
    sequence: pp.Sequence
    matrix_xyz: tuple[int, int, int]
    fov_m: tuple[float, float, float]
    delay_s: float
    tr_s: tuple[float, float]
    flip_deg: float
    rf_duration_s: float
    gamma_hz_per_t: float
    indices_zyx: NDArray[np.int_]
    kspace_xyz: NDArray[np.float64]
    n_scans: int
    dwell_s: float
    freq_offset: float


@dataclass(frozen=True)
class SpdsAfiTrPlan:
    """Keep the geometry and RF-to-ADC timing shared by both TRs."""

    matrix_xyz: tuple[int, int, int]
    fov_m: tuple[float, float, float]
    tr_s: tuple[float, float]
    delay_s: float
    flip_deg: float
    rf_duration_s: float
    indices_zyx: NDArray[np.int_]
    kspace_xyz: NDArray[np.float64]
    n_scans: int
    n_dummies: int
    dwell_s: float
    freq_offset: float
    spoiler_cycles: float
    spoiler_duration_s: float
    _system: pp.Opts
    _rf: SimpleNamespace
    _adc: SimpleNamespace
    _encoding_duration: SimpleNamespace
    _grad_ramp_time: float
    _spoilers: tuple[SimpleNamespace, ...]
    _tr_delays_s: tuple[float, float]

    @property
    def point_count(self) -> int:
        return len(self.indices_zyx)

    def _point_gradients(self, point: NDArray[np.float64]) -> tuple[SimpleNamespace, ...]:
        flat_time = self._encoding_duration.delay - 2 * self._grad_ramp_time
        return tuple(
            pp.make_trapezoid(
                axis, amplitude=float(amplitude), rise_time=self._grad_ramp_time, flat_time=flat_time,
                fall_time=self._grad_ramp_time, system=self._system,
            )
            for axis, amplitude in zip("xyz", point / self.delay_s, strict=True)
            if amplitude != 0
        )

    def _append_tr(
        self, sequence: pp.Sequence, tr_index: int, gradients: tuple[SimpleNamespace, ...] | None = None,
    ) -> None:
        if gradients is None:
            sequence.add_block(self._rf, self._encoding_duration)
        else:
            sequence.add_block(self._rf, self._adc, *gradients, self._encoding_duration)
        sequence.add_block(*self._spoilers)
        if (tail := self._tr_delays_s[tr_index]) > 0:
            sequence.add_block(pp.make_delay(tail))

    def build_tr(self, tr_index: int, index: int, *, dummy: bool = False) -> pp.Sequence:
        """Build a selected point or a dummy with the short or long following TR.

        Index zero for the TR has a short following interval and measures
        the signal after the previous long interval. Index one is the converse.
        """
        _integer("TR index", tr_index, 0)
        _integer("Point index", index, 0)
        count = self.n_dummies if dummy else self.point_count
        if tr_index > 1 or index >= count:
            raise ValueError("SPDS AFI TR or point index is outside the selected range.")
        gradients = None if dummy else self._point_gradients(self.kspace_xyz[index])
        sequence = pp.Sequence(self._system)
        self._append_tr(sequence, tr_index, gradients)
        _check_timing(sequence)
        return sequence

    def _assemble(self) -> SpdsAfiPlan:
        sequence = pp.Sequence(self._system)
        sequence.add_block(pp.make_delay(_ceil_raster(_LEAD_IN_S, self._system.block_duration_raster)))
        for _ in range(self.n_dummies):
            self._append_tr(sequence, 0)
            self._append_tr(sequence, 1)
        point_blocks = [self._point_gradients(point) for point in self.kspace_xyz]
        for _ in range(self.n_scans):
            for gradients in point_blocks:
                self._append_tr(sequence, 0, gradients)
                self._append_tr(sequence, 1, gradients)
        for key, value in {
            "Name": "spds_afi",
            "Matrix": self.matrix_xyz,
            "FOV": self.fov_m,
            "RFToSampleTime": self.delay_s,
            "TR1": self.tr_s[0],
            "TR2": self.tr_s[1],
            "FlipAngleDeg": self.flip_deg,
            "RFDuration": self.rf_duration_s,
            "FrequencyOffset": self.freq_offset,
            "DwellTime": self.dwell_s,
            "Scans": self.n_scans,
            "DummyPairs": self.n_dummies,
            "SpoilerCycles": self.spoiler_cycles,
            "SpoilerExtent": _SPOILER_EXTENT_M,
            "SpoilerDuration": self.spoiler_duration_s,
            "AFIContrastOrder": "after_long after_short",
            "ADCShift": 0.0,
            "Axes": "xyz",
            "ReadoutSamples": 2,
        }.items():
            sequence.set_definition(key, value)
        _check_timing(sequence)
        return SpdsAfiPlan(
            sequence, self.matrix_xyz, self.fov_m, self.delay_s, self.tr_s, self.flip_deg,
            self.rf_duration_s, float(self._system.gamma), self.indices_zyx, self.kspace_xyz,
            self.n_scans, self.dwell_s, self.freq_offset,
        )


def _integer(name: str, value: int, minimum: int) -> None:
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _check_counts(matrix_xyz: tuple[int, int, int], n_scans: int, n_dummies: int) -> None:
    if len(matrix_xyz) != 3:
        raise ValueError("Supply three matrix sizes in XYZ order.")
    for name, value, minimum in zip(("n_x", "n_y", "n_z"), matrix_xyz, (2, 2, 1), strict=True):
        _integer(name, value, minimum)
    _integer("n_scans", n_scans, 1)
    _integer("n_dummies", n_dummies, 0)


def _check_trs(tr_1: float, tr_2: float) -> None:
    if not np.all(np.isfinite((tr_1, tr_2))) or not 0 < tr_1 < tr_2:
        raise ValueError("Supply finite repetition times with 0 < TR1 < TR2.")


def _check_timing(sequence: pp.Sequence) -> None:
    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"SPDS AFI Pulseq timing check failed: {errors}")


def estimate_spds_afi_scan_time(
    matrix_xyz: tuple[int, int, int], *, tr_1: float, tr_2: float, n_scans: int, n_dummies: int,
) -> float:
    """Return one lead-in plus all acquired and dummy pair durations in seconds."""
    _check_counts(matrix_xyz, n_scans, n_dummies)
    _check_trs(tr_1, tr_2)
    pair_count = _spds_point_count(tuple(matrix_xyz)) * n_scans + n_dummies
    return float(_LEAD_IN_S + pair_count * (tr_1 + tr_2))


def plan_spds_afi_trs(
    *,
    system: pp.Opts,
    n_x: int = 16,
    n_y: int = 16,
    n_z: int = 1,
    fov_m: tuple[float, float, float] = (0.24, 0.24, 0.24),
    delay_s: float = 350e-6,
    tr_1: float = 10e-3,
    tr_2: float = 50e-3,
    rf_duration: float = 20e-6,
    flip_deg: float = 60.0,
    dwell: float = 20e-6,
    n_scans: int = 1,
    n_dummies: int = 10,
    grad_ramp_time: float = 400e-6,
    plateau_guard_s: float = 300e-6,
    spoiler_cycles: float = 80.0,
    spoiler_duration_s: float = 2e-3,
    freq_offset: float = 0.0,
) -> SpdsAfiTrPlan:
    """Plan a short/long TR pair for each Cartesian single-point encoding.

    All times are in seconds. The common delay runs from the RF centre
    to the centre of the first of two ADC samples. A singleton Z matrix
    gives an XY projection. Dummy pairs have RF and spoilers at the same
    times as measured pairs, with no ADC or encoding gradients.
    Spoiler cycles refer to 22 cm on each physical axis. The spoiler
    duration includes both ramps.
    """
    matrix = (n_x, n_y, n_z)
    _check_counts(matrix, n_scans, n_dummies)
    matrix = tuple(map(int, matrix))
    _check_trs(tr_1, tr_2)
    fov = np.asarray(fov_m, dtype=float)
    if fov.shape != (3,) or not np.all(np.isfinite(fov) & (fov > 0)):
        raise ValueError("Supply positive, finite FOVs in physical XYZ.")
    times = (delay_s, rf_duration, dwell, grad_ramp_time)
    if not np.all(np.isfinite((*times, plateau_guard_s, flip_deg, freq_offset, system.gamma))):
        raise ValueError("SPDS AFI requires finite inputs.")
    if min(times) <= 0 or plateau_guard_s < 0 or not 0 < flip_deg < 90 or system.gamma <= 0:
        raise ValueError("Use positive timings, a nonnegative plateau guard and a flip angle below 90 degrees.")
    if not np.all(np.isfinite((spoiler_cycles, spoiler_duration_s))) or min(spoiler_cycles, spoiler_duration_s) <= 0:
        raise ValueError("Spoiler cycles and duration must be positive and finite.")
    for value, raster, name in (
        (spoiler_duration_s, system.grad_raster_time, "Spoiler duration"),
        (spoiler_duration_s, system.block_duration_raster, "Spoiler duration"),
        (tr_1, system.block_duration_raster, "TR1"),
        (tr_2, system.block_duration_raster, "TR2"),
        (rf_duration, system.rf_raster_time, "RF duration"),
        (grad_ramp_time, system.grad_raster_time, "Gradient ramp"),
        (dwell, system.adc_raster_time, "Dwell"),
    ):
        _raster_aligned(value, raster, name)

    rf_delay = _ceil_raster(max(grad_ramp_time + plateau_guard_s, system.rf_dead_time), system.rf_raster_time)
    rf = pp.make_block_pulse(
        np.deg2rad(flip_deg), duration=rf_duration, delay=rf_delay,
        phase_offset=0.0, freq_offset=freq_offset, use="excitation", system=system,
    )
    rf_center = rf.delay + rf.center
    adc_delay = rf_center + delay_s - dwell / 2
    _raster_aligned(adc_delay, system.rf_raster_time, "ADC start")
    adc_delay = round(adc_delay / system.rf_raster_time) * system.rf_raster_time
    if adc_delay < pp.calc_duration(rf) - 1e-12 or adc_delay < system.adc_dead_time - 1e-12:
        raise ValueError("The RF-to-sample delay is too short for RF and ADC timing.")
    adc = pp.make_adc(2, dwell=dwell, delay=adc_delay, freq_offset=freq_offset, phase_offset=0.0, system=system)
    delay_s = adc.delay + dwell / 2 - rf_center
    encoding_s = _ceil_raster(pp.calc_duration(adc) + plateau_guard_s, system.grad_raster_time) + grad_ramp_time
    encoding_duration = pp.make_delay(encoding_s)
    spoiled_s = encoding_s + spoiler_duration_s
    if tr_1 < spoiled_s - 1e-12:
        raise ValueError(f"TR1 is too short for the RF, readout, encoding and spoilers. Minimum {spoiled_s*1e3:.6g} ms.")
    try:
        spoilers = tuple(
            pp.make_trapezoid(axis, area=spoiler_cycles / extent, duration=spoiler_duration_s, system=system)
            for axis, extent in zip("xyz", _SPOILER_EXTENT_M, strict=True)
        )
    except (AssertionError, ValueError) as error:
        raise ValueError("Spoiler exceeds the gradient limits. Increase spoiler duration or reduce spoiler cycles.") from error
    indices_zyx = np.argwhere(np.stack(tuple(_spds_mask_planes(matrix))))
    kspace_xyz = (indices_zyx[:, ::-1] - np.asarray(matrix) // 2) / fov
    return SpdsAfiTrPlan(
        matrix, tuple(map(float, fov)), (float(tr_1), float(tr_2)), float(delay_s), float(flip_deg), float(rf_duration),
        indices_zyx, kspace_xyz, int(n_scans), int(n_dummies), float(dwell), float(freq_offset),
        float(spoiler_cycles), float(spoiler_duration_s), system, rf, adc,
        encoding_duration, grad_ramp_time, spoilers, (max(0.0, tr_1 - spoiled_s), tr_2 - spoiled_s),
    )


def build_spds_afi(**parameters) -> SpdsAfiPlan:
    """Build the complete interleaved sequence, with one ADC pair at each point."""
    return plan_spds_afi_trs(**parameters)._assemble()


build_spds_afi.__signature__ = signature(plan_spds_afi_trs).replace(return_annotation=SpdsAfiPlan)


def analyze_spds_afi(
    image_after_long: ArrayLike,
    image_after_short: ArrayLike,
    *,
    tr_s: tuple[float, float],
    rf_duration_s: float,
    gamma_hz_per_t: float,
    threshold_fraction: float = 0.10,
) -> NDArray[np.float64]:
    """Estimate the transmit field magnitude in T using the AFI approximation.

    The short-to-long magnitude ratio assumes efficient spoiling, a short
    TR pair relative to longitudinal relaxation, and an on-resonance
    rectangular RF pulse. Voxels below either image's relative magnitude
    threshold or outside the physical AFI ratio range are NaN.
    """
    tr = np.asarray(tr_s, dtype=float)
    if tr.shape != (2,):
        raise ValueError("Supply exactly two repetition times in short/long order.")
    _check_trs(*tr)
    if (not np.all(np.isfinite((rf_duration_s, gamma_hz_per_t, threshold_fraction)))
            or min(rf_duration_s, gamma_hz_per_t) <= 0 or not 0 <= threshold_fraction < 1):
        raise ValueError("Supply positive RF duration and gyromagnetic ratio, and a threshold in [0, 1).")
    long, short = np.asarray(image_after_long), np.asarray(image_after_short)
    if (long.shape != short.shape or long.ndim == 0 or not long.size
            or not all(np.issubdtype(image.dtype, np.number) for image in (long, short))):
        raise ValueError("Supply nonempty numeric images with matching geometry.")
    long_mag = np.abs(long.astype(np.complex128, copy=False))
    short_mag = np.abs(short.astype(np.complex128, copy=False))
    finite = np.isfinite(long_mag) & np.isfinite(short_mag)
    valid = (finite
             & (long_mag > threshold_fraction * np.max(long_mag, where=finite, initial=0))
             & (short_mag > threshold_fraction * np.max(short_mag, where=finite, initial=0)))
    ratio = np.full(long.shape, np.nan)
    np.divide(short_mag, long_mag, out=ratio, where=valid & (short_mag <= long_mag))
    n = tr[1] / tr[0]
    valid &= ratio >= 1 / n
    cosine = (n * ratio[valid] - 1) / (n - ratio[valid])
    field_t = np.full(long.shape, np.nan)
    field_t[valid] = np.arccos(np.clip(cosine, 0.0, 1.0)) / (2 * np.pi * gamma_hz_per_t * rf_duration_s)
    return field_t
