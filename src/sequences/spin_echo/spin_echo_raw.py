"""Spin echo with direct digital RF amplitude on supporting controllers."""

from math import isfinite
from numbers import Real

import numpy as np
import pypulseq as pp

from .spin_echo import _build_spin_echo


def build_spin_echo_raw(
    *,
    system: pp.Opts,
    te: float = 150e-3,
    tr: float = 1.0,
    rf_duration: float = 800e-6,
    rf_ref_duration_s: float | None = None,
    n_readout: int = 1000,
    dwell: float = 100e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    tx_exc_phase_deg: float = 0.0,
    tx_ref_phase_deg: float = 0.0,
    rf_exc_percent: float = 2.0,
    rf_ref_percent: float = 4.0,
    shims_mt_per_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> pp.Sequence:
    """Encode RF amplitudes at 1 Hz per digital unit and static XYZ shims in mT/m.

    The shim offsets default to zero and are encoded for the controller.
    Durations are in seconds. Each pulse uses its own digital amplitude.
    Omitting the refocusing duration uses the excitation duration for both.
    """
    offsets = np.asarray(shims_mt_per_m, dtype=object)
    try:
        valid_shims = offsets.shape == (3,) and all(
            isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
            for value in offsets
        )
    except OverflowError:
        valid_shims = False
    if not valid_shims:
        raise ValueError("Shim offsets must contain three finite real values in XYZ order (mT/m).")
    shims = tuple(map(float, offsets))
    for percent in (rf_exc_percent, rf_ref_percent):
        if isinstance(percent, (bool, np.bool_)) or not np.isfinite(percent) or not 0 < percent <= 100:
            raise ValueError("Both RF amplitudes must be in (0, 100] percent.")
    refocusing_duration = rf_duration if rf_ref_duration_s is None else rf_ref_duration_s
    sequence = _build_spin_echo(
        system=system, te=te, tr=tr, rf_duration=rf_duration, refocusing_duration=refocusing_duration,
        flip_exc_deg=360 * rf_duration * (rf_exc_percent / 100),
        flip_ref_deg=360 * refocusing_duration * (rf_ref_percent / 100),
        n_readout=n_readout, dwell=dwell, n_scans=n_scans, n_dummies=n_dummies,
        freq_offset=freq_offset, tx_exc_phase_deg=tx_exc_phase_deg, tx_ref_phase_deg=tx_ref_phase_deg,
    )
    sequence.set_definition("Name", "spin_echo_raw")
    sequence.set_definition("RFReferenceHzPerUnit", 1.0)
    sequence.set_definition("ExcitationRFAmplitudePercent", rf_exc_percent)
    sequence.set_definition("RefocusingRFAmplitudePercent", rf_ref_percent)
    sequence.set_definition("ShimOffsets_mT_per_m", shims)
    return sequence
