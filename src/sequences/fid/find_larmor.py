"""Build, analyze and run Larmor frequency calibration from a FID."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike
import pypulseq as pp

from .fid import FidAnalysis, analyze_fid, build_fid


def build_find_larmor(
    *,
    system: pp.Opts,
    tr: float = 1.0,
    rf_duration: float = 200e-6,
    flip_angle_deg: float = 90.0,
    acq_delay: float = 2e-3,
    n_readout: int = 1000,
    dwell: float = 25e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    tx_phase_deg: float = 0.0,
) -> pp.Sequence:
    """Build the FID for one Larmor frequency estimate.

    Times are in seconds and angles in degrees. The frequency offset in Hz
    applies to both RF and ADC relative to the reference carrier. A scan
    includes 600 µs of preparation before RF. Dummy scans retain the TR
    without an ADC event.
    """
    sequence = build_fid(
        system=system, tr=tr, rf_duration=rf_duration, flip_angle_deg=flip_angle_deg,
        acq_delay=acq_delay, n_readout=n_readout, dwell=dwell, n_scans=n_scans,
        n_dummies=n_dummies, freq_offset=freq_offset, tx_phase_deg=tx_phase_deg,
    )
    sequence.set_definition("Name", "find_larmor")
    return sequence


@dataclass(frozen=True)
class FindLarmorAnalysis:
    """FID analysis, measured spectral peak and proposed frequency in Hz."""

    fid: FidAnalysis
    effective_rx_frequency_hz: float
    peak_offset_hz: float
    estimated_frequency_hz: float


def analyze_find_larmor(
    windows: ArrayLike,
    *,
    dwell_s: float,
    effective_rx_frequency_hz: float,
    spectrum_to_rf_sign: Literal[-1, 1],
) -> FindLarmorAnalysis:
    """Estimate Larmor frequency from all useful ADC windows of one acquisition.

    Windows are complex samples with axes [scan, sample]. The receiver provides
    the effective dwell and absolute receive frequency, including any sequence
    offset. Use a sign of +1 when a resonance above the receive frequency
    produces a positive FFT offset, or -1 when it produces a negative offset.
    The estimate uses the strongest magnitude bin without interpolation.
    """
    if not np.isfinite(effective_rx_frequency_hz) or effective_rx_frequency_hz <= 0:
        raise ValueError("Effective receive frequency must be finite and positive.")
    if spectrum_to_rf_sign not in (-1, 1) or isinstance(spectrum_to_rf_sign, (bool, np.bool_)):
        raise ValueError("Spectrum to RF sign must be -1 or +1.")

    fid = analyze_fid(windows, dwell_s=dwell_s)
    if fid.spectrum.size < 2:
        raise ValueError("Find Larmor requires at least two samples per scan.")
    magnitude = np.abs(fid.spectrum)
    if not np.all(np.isfinite(magnitude)) or not np.any(magnitude):
        raise ValueError("Find Larmor requires a finite, nonzero spectrum.")

    peak_offset_hz = float(fid.frequency_hz[np.argmax(magnitude)])
    estimated_frequency_hz = float(effective_rx_frequency_hz + spectrum_to_rf_sign * peak_offset_hz)
    if not np.isfinite(estimated_frequency_hz) or estimated_frequency_hz <= 0:
        raise ValueError("Estimated frequency must be finite and positive.")

    return FindLarmorAnalysis(fid, float(effective_rx_frequency_hz), peak_offset_hz, estimated_frequency_hz)


class _Window(Protocol):
    @property
    def samples(self) -> ArrayLike: ...

    @property
    def dwell_s(self) -> float: ...


class _Outcome(Protocol):
    @property
    def status(self) -> str: ...

    @property
    def detail(self) -> str: ...

    @property
    def effective_rx_frequency_hz(self) -> float | None: ...


class _Acquisition(Protocol):
    """Result returned by the caller's acquisition function."""

    @property
    def windows(self) -> tuple[_Window, ...]: ...

    @property
    def outcome(self) -> _Outcome: ...


@dataclass(frozen=True)
class FindLarmorStep:
    requested_offset_hz: float
    acquisition: _Acquisition
    analysis: FindLarmorAnalysis


@dataclass(frozen=True)
class FindLarmorCalibration:
    steps: tuple[FindLarmorStep, ...]
    proposed_frequency_hz: float


def run_find_larmor(
    acquire: Callable[[pp.Sequence], _Acquisition],
    *,
    system: pp.Opts,
    reference_frequency_hz: float,
    spectrum_to_rf_sign: Literal[-1, 1],
    n_acquisitions: int = 2,
    **fid_parameters,
) -> FindLarmorCalibration:
    """Apply working frequency offsets and verify the last with a fresh FID.

    The acquisition function takes a Pulseq sequence. Its result has
    ordered ``windows`` with complex ``samples`` and effective ``dwell_s``.
    Its ``outcome`` has ``status``, ``detail`` and ``effective_rx_frequency_hz``.
    The reference frequency is the carrier used by that function. The
    final effective frequency is the proposal. The final analysis retains
    the measured residual for review before any profile change.
    """
    return _run_frequency_search(
        acquire, build_find_larmor, system=system, reference_frequency_hz=reference_frequency_hz,
        spectrum_to_rf_sign=spectrum_to_rf_sign, n_acquisitions=n_acquisitions,
        sequence_parameters=fid_parameters,
    )


def _run_frequency_search(
    acquire, build_sequence, *, system, reference_frequency_hz, spectrum_to_rf_sign,
    n_acquisitions, sequence_parameters,
) -> FindLarmorCalibration:
    if type(n_acquisitions) is not int or n_acquisitions < 2:
        raise ValueError("Find Larmor calibration requires at least two acquisitions.")
    if not isfinite(reference_frequency_hz) or reference_frequency_hz <= 0:
        raise ValueError("Reference frequency must be finite and positive.")
    if spectrum_to_rf_sign not in (-1, 1) or isinstance(spectrum_to_rf_sign, (bool, np.bool_)):
        raise ValueError("Spectrum to RF sign must be -1 or +1.")
    if "freq_offset" in sequence_parameters:
        raise ValueError("Find Larmor calibration sets the sequence frequency offset for each acquisition.")

    steps = []
    requested_offset_hz = 0.0
    for _ in range(n_acquisitions):
        sequence = build_sequence(
            system=system, freq_offset=requested_offset_hz, **sequence_parameters,
        )
        acquisition = acquire(sequence)
        if acquisition.outcome.status != "completed":
            raise RuntimeError(acquisition.outcome.detail or "Find Larmor acquisition failed.")
        effective_frequency_hz = acquisition.outcome.effective_rx_frequency_hz
        if effective_frequency_hz is None:
            raise ValueError("Find Larmor requires the controller's effective receive frequency.")
        expected_scans = sequence.definitions["Scans"]
        if len(acquisition.windows) != expected_scans:
            raise ValueError("Find Larmor requires all the planned ADC windows.")
        samples = np.stack([window.samples for window in acquisition.windows])
        if samples.shape != (expected_scans, sequence.definitions["ReadoutSamples"]):
            raise ValueError("Find Larmor received the wrong ADC sample count or shape.")
        dwell_s = acquisition.windows[0].dwell_s
        if any(window.dwell_s != dwell_s for window in acquisition.windows):
            raise ValueError("Find Larmor requires a common effective dwell across scans.")
        analysis = analyze_find_larmor(
            samples,
            dwell_s=dwell_s,
            effective_rx_frequency_hz=effective_frequency_hz,
            spectrum_to_rf_sign=spectrum_to_rf_sign,
        )
        steps.append(FindLarmorStep(requested_offset_hz, acquisition, analysis))
        requested_offset_hz = analysis.estimated_frequency_hz - reference_frequency_hz

    return FindLarmorCalibration(tuple(steps), analysis.effective_rx_frequency_hz)
