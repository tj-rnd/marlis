"""Estimate and verify Larmor frequency with spin echo acquisitions."""

from typing import Literal

import pypulseq as pp

from ..fid.find_larmor import FindLarmorCalibration, _run_frequency_search, analyze_find_larmor
from .spin_echo import build_spin_echo


def build_find_larmor_se(
    *, system: pp.Opts, double_refocus_duration: bool = False, **echo_parameters,
) -> pp.Sequence:
    """Build the echo for one frequency estimate."""
    sequence = build_spin_echo(
        system=system, double_refocus_duration=double_refocus_duration, **echo_parameters,
    )
    sequence.set_definition("Name", "spin_echo_find_larmor")
    return sequence


def analyze_find_larmor_se(windows, *, dwell_s, effective_rx_frequency_hz, spectrum_to_rf_sign):
    """Estimate the strongest spectral bin of the complex averaged echo."""
    return analyze_find_larmor(windows, dwell_s=dwell_s,
                               effective_rx_frequency_hz=effective_rx_frequency_hz,
                               spectrum_to_rf_sign=spectrum_to_rf_sign)


def run_find_larmor_se(
    acquire,
    *,
    system: pp.Opts,
    reference_frequency_hz: float,
    spectrum_to_rf_sign: Literal[-1, 1],
    n_acquisitions: int = 2,
    double_refocus_duration: bool = False,
    **echo_parameters,
) -> FindLarmorCalibration:
    """Retune from the echo and remeasure the final setting."""
    return _run_frequency_search(
        acquire, build_find_larmor_se, system=system, reference_frequency_hz=reference_frequency_hz,
        spectrum_to_rf_sign=spectrum_to_rf_sign, n_acquisitions=n_acquisitions,
        sequence_parameters={**echo_parameters, "double_refocus_duration": double_refocus_duration},
    )
