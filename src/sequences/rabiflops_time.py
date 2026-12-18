"""Build and analyze fixed-amplitude FID and spin-echo RF duration sweeps."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pypulseq as pp

from .fid.fid import build_fid
from .fid.rabiflops import _fit_response, _spectral_response
from .spin_echo.spin_echo import build_spin_echo


@dataclass(frozen=True)
class RabiflopsTimePlan:
    durations_s: NDArray[np.float64]
    amplitude_percent: float
    rf_full_scale_hz: float
    n_scans: int
    n_dummies: int
    echo: bool
    double_refocus_duration: bool
    refocusing_ratio: float
    _system: pp.Opts
    _sequence_parameters: dict

    def build_point(self, index: int, *, n_scans: int | None = None,
                    n_dummies: int | None = None) -> pp.Sequence:
        """Build one duration group, optionally limiting repetitions for a preview."""
        duration_s = float(self.durations_s[index])
        amplitude_hz = self.rf_full_scale_hz * (self.amplitude_percent / 100)
        exc_area_deg = 360 * amplitude_hz * duration_s
        settings = dict(
            self._sequence_parameters, system=self._system, rf_duration=duration_s,
            n_scans=self.n_scans if n_scans is None else n_scans,
            n_dummies=self.n_dummies if n_dummies is None else n_dummies,
        )
        if self.echo:
            return build_spin_echo(
                **settings, flip_exc_deg=exc_area_deg, flip_ref_deg=self.refocusing_ratio * exc_area_deg,
                double_refocus_duration=self.double_refocus_duration,
            )
        return build_fid(**settings, flip_angle_deg=exc_area_deg)

    def build(self) -> pp.Sequence:
        """Encode all durations in order, with dummies before scans at each point."""
        sequence = pp.Sequence(self._system)
        for index, duration_s in enumerate(self.durations_s):
            try:
                point = self.build_point(index)
            except ValueError as error:
                raise ValueError(f"RF duration {duration_s * 1e6:.8g} µs: {error}") from error
            for block_id in point.block_events:
                block = point.get_block(block_id)
                events = [event for event in (block.rf, block.adc) if event is not None]
                sequence.add_block(pp.make_delay(block.block_duration), *events)

        for key in ("TR", "TE", "AcquisitionDelay", "ReadoutSamples", "DwellTime", "ShimMode", "ADCShift"):
            if key in point.definitions:
                sequence.set_definition(key, point.definitions[key])
        sequence.set_definition("Name", "spin_echo_rabiflops_time" if self.echo else "rabiflops_time")
        sequence.set_definition("RFExcitationDurations", self.durations_s)
        sequence.set_definition("RFExcitationAmplitudePercent", self.amplitude_percent)
        sequence.set_definition("ScansPerPoint", self.n_scans)
        sequence.set_definition("DummiesPerPoint", self.n_dummies)
        if self.echo:
            duration_ratio = 2 if self.double_refocus_duration else 1
            sequence.set_definition("RFRefocusingDurations", duration_ratio * self.durations_s)
            sequence.set_definition("RefocusingRatio", self.refocusing_ratio)
            sequence.set_definition(
                "RFRefocusingAmplitudePercent", self.amplitude_percent * (self.refocusing_ratio / duration_ratio),
            )

        valid, errors = sequence.check_timing()
        if not valid:
            raise ValueError(f"Pulseq timing check failed: {errors}")
        return sequence


def plan_rabiflops_time(
    *, system: pp.Opts, echo: bool, rf_full_scale_hz: float,
    amplitude_percent: float = 10.0, start_duration_s: float = 100e-6,
    end_duration_s: float = 600e-6, n_points: int = 11, n_scans: int = 1,
    n_dummies: int = 0, double_refocus_duration: bool = False, refocusing_ratio: float = 2.0,
    **sequence_parameters,
) -> RabiflopsTimePlan:
    """Plan a duration sweep in seconds at a fixed digital RF percentage.

    The endpoints must fit the RF raster and timing grid. Intermediate points
    are rounded to the closest compatible duration and stay strictly increasing.
    The spin-echo ratio specifies refocusing area relative to excitation.
    At equal durations it is the amplitude ratio. Doubling the refocusing
    duration halves the amplitude ratio.
    """
    if not isinstance(echo, (bool, np.bool_)) or not isinstance(double_refocus_duration, (bool, np.bool_)):
        raise ValueError("Echo and double refocus duration must be Boolean.")
    if double_refocus_duration and not echo:
        raise ValueError("Double refocus duration is only available for Spin Echo.")
    for name, count, minimum in (
        ("Points", n_points, 2), ("Scans", n_scans, 1), ("Dummy scans", n_dummies, 0),
    ):
        if (not isinstance(count, (int, np.integer))
                or isinstance(count, (bool, np.bool_)) or count < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.all(np.isfinite((rf_full_scale_hz, amplitude_percent))) or rf_full_scale_hz <= 0:
        raise ValueError("RF full scale must be finite and positive, and RF amplitude must be finite.")
    if not 0 < amplitude_percent <= 100:
        raise ValueError("Fixed excitation amplitude must be in (0, 100] percent.")
    if not np.isfinite(refocusing_ratio) or refocusing_ratio <= 0:
        raise ValueError("Refocusing ratio must be finite and positive.")
    if echo:
        duration_ratio = 2 if double_refocus_duration else 1
        refocusing_percent = amplitude_percent * (refocusing_ratio / duration_ratio)
        if not 0 < refocusing_percent <= 100:
            raise ValueError("Refocusing amplitude exceeds the RF range. Adjust the fixed amplitude or refocusing ratio.")
    if (not np.all(np.isfinite((start_duration_s, end_duration_s)))
            or not 0 < start_duration_s < end_duration_s):
        raise ValueError("RF durations must be positive with an end duration greater than the start.")

    rf_raster = system.rf_raster_time
    rf_ticks = np.array([start_duration_s, end_duration_s]) / rf_raster
    if not np.allclose(rf_ticks, np.rint(rf_ticks), atol=1e-6, rtol=0):
        raise ValueError("The start and end durations must fit the RF raster.")
    first_tick, last_tick = (int(round(ticks)) for ticks in rf_ticks)
    if first_tick < 1:
        raise ValueError("The start duration must be at least one RF raster tick.")

    # Length changes in spin echo shift pulse centres by half that change.
    block_step = system.block_duration_raster * (2 if echo else 1)
    step_ticks = Fraction(block_step / rf_raster).limit_denominator().numerator
    increments, remainder = divmod(last_tick - first_tick, step_ticks)
    if remainder:
        raise ValueError(
            f"The duration range must be a multiple of {step_ticks * rf_raster * 1e6:.8g} µs"
            " to preserve the sequence timing."
        )
    if increments + 1 < n_points:
        raise ValueError("The duration range has too few distinct RF timings for the number of points.")
    durations_s = (first_tick + step_ticks * np.rint(np.linspace(0, increments, n_points))) * rf_raster
    durations_s.flags.writeable = False
    return RabiflopsTimePlan(
        durations_s, float(amplitude_percent), float(rf_full_scale_hz), int(n_scans), int(n_dummies),
        bool(echo), bool(double_refocus_duration), float(refocusing_ratio), system, sequence_parameters,
    )


@dataclass(frozen=True)
class RabiflopsTimeAnalysis:
    durations_s: NDArray[np.float64]
    response: NDArray[np.float64]
    best_index: int
    rf_90_duration_s: float | None
    fit_parameters: tuple[float, float, float, float] | None
    fit_detail: str
    proposed_rf_full_scale_hz: float | None


def analyze_rabiflops_time(
    windows: ArrayLike, durations_s: ArrayLike, *, dwell_s: float, amplitude_percent: float,
    echo: bool, integration_width_hz: float = 5000.0, phase_width_hz: float = 50_000.0,
    exclude_last: int = 0, refocusing_ratio: float = 2.0,
) -> RabiflopsTimeAnalysis:
    """Measure the time sweep in [duration, scan, sample] order.

    FID fit parameters use microseconds. The echo uses the largest magnitude
    of the averaged signal and estimates 90° from an interior response peak
    at a refocusing ratio of two.
    """
    samples = np.asarray(windows)
    durations = np.asarray(durations_s, dtype=float)
    if (samples.ndim != 3 or min(samples.shape) == 0 or not np.iscomplexobj(samples)
            or not np.all(np.isfinite(samples))):
        raise ValueError("Supply finite complex ADC data with axes [duration, scan, sample].")
    if (durations.shape != (len(samples),) or durations.size < 2 or not np.all(np.isfinite(durations))
            or durations[0] <= 0 or np.any(np.diff(durations) <= 0)):
        raise ValueError("Supply one positive, strictly increasing duration per group.")
    if not np.all(np.isfinite((dwell_s, amplitude_percent))) or not (dwell_s > 0 and 0 < amplitude_percent <= 100):
        raise ValueError("Dwell must be positive, and fixed amplitude must be in (0, 100] percent.")

    fit = None
    rf_90_s = None
    detail = ""
    if echo:
        if not np.isfinite(refocusing_ratio) or refocusing_ratio <= 0:
            raise ValueError("Refocusing ratio must be finite and positive.")
        response = np.max(np.abs(samples.mean(axis=1)), axis=-1)
        if not np.all(np.isfinite(response)):
            raise ValueError("Rabiflops produced nonfinite echo peaks.")
        best = int(np.argmax(response))
        if refocusing_ratio != 2:
            detail = "An RF full-scale estimate requires a refocusing ratio of 2."
        elif 0 < best < len(response) - 1 and response[best] > max(0.0, response[0], response[-1]):
            rf_90_s = float(durations[best])
        else:
            detail = "No interior echo maximum was found in the sweep."
    else:
        if (not np.all(np.isfinite((integration_width_hz, phase_width_hz)))
                or min(integration_width_hz, phase_width_hz) <= 0):
            raise ValueError("Spectral widths must be finite and positive.")
        if type(exclude_last) is not int or not 0 <= exclude_last < len(durations):
            raise ValueError("Exclusion count must leave at least one measured duration.")
        *_, response = _spectral_response(
            samples, dwell_s=dwell_s, integration_width_hz=integration_width_hz, phase_width_hz=phase_width_hz,
        )
        fit_count = len(durations) - exclude_last
        fit, detail = _fit_response(durations[:fit_count] * 1e6, response[:fit_count])
        best = int(np.argmax(response))
        if fit is not None:
            estimate_s = np.pi / (2 * fit[1]) * 1e-6
            if durations[0] < estimate_s < durations[fit_count - 1]:
                rf_90_s = float(estimate_s)
            else:
                detail = "Fitted 90° duration lies outside the measured fit range."

    proposed_scale = None if rf_90_s is None else 100 / (4 * rf_90_s * amplitude_percent)
    return RabiflopsTimeAnalysis(durations, response, best, rf_90_s, fit, detail, proposed_scale)
