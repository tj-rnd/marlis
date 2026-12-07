"""Search static XYZ shim offsets using the time-domain echo peak."""

import numpy as np
import pypulseq as pp

from ..fid.fid import analyze_fid
from ..fid.shimming import ShimOffsets, ShimmingResult, _search_shims
from .spin_echo import build_spin_echo


def build_shimming_se(
    *, system: pp.Opts, rf_duration: float = 800e-6,
    double_refocus_duration: bool = False, **echo_parameters,
) -> pp.Sequence:
    """Build the echo for one candidate shim setting."""
    sequence = build_spin_echo(
        system=system, rf_duration=rf_duration, double_refocus_duration=double_refocus_duration, **echo_parameters,
    )
    sequence.set_definition("Name", "spin_echo_shimming")
    return sequence


def _analyze_echo_peak(samples, *, dwell_s):
    # Shim history uses the shared time, average and spectrum representation.
    signal = analyze_fid(samples, dwell_s=dwell_s)
    peak = float(np.max(np.abs(signal.average)))
    if not np.isfinite(peak):
        raise ValueError("Echo peak must be finite.")
    return signal, peak


def run_shimming_se(
    acquire,
    *,
    sequence: pp.Sequence,
    initial_offsets_mt_per_m: ShimOffsets,
    start_range_mt_per_m: float = 0.2,
    end_range_mt_per_m: float = 0.01,
    range_factor: float = 0.75,
    on_trial=None,
    on_measurement=None,
) -> ShimmingResult:
    """Search with the same XYZ trials as FID and score the averaged echo."""
    if sequence.definitions.get("Name") != "spin_echo_shimming":
        raise ValueError("Supply a sequence from spin echo build_shimming_se.")
    return _search_shims(
        acquire, _analyze_echo_peak, sequence=sequence, initial_offsets_mt_per_m=initial_offsets_mt_per_m,
        start_range_mt_per_m=start_range_mt_per_m,
        end_range_mt_per_m=end_range_mt_per_m, range_factor=range_factor,
        on_trial=on_trial, on_measurement=on_measurement,
        empty_validation_detail="Final shim acquisition has no echo signal.",
    )
