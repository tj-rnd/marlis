"""Spin echo with direct digital RF amplitude on supporting controllers."""

from math import isfinite
from numbers import Real

import numpy as np
import pypulseq as pp

from .spin_echo import build_spin_echo


def build_spin_echo_raw(
    *,
    system: pp.Opts,
    rf_exc_percent: float = 2.0,
    rf_ref_percent: float = 4.0,
    rf_duration: float = 800e-6,
    shims_mt_per_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    **timing,
) -> pp.Sequence:
    """Encode RF amplitudes at 1 Hz per digital unit and static XYZ shims in mT/m.

    The shim offsets default to zero and are encoded for the controller.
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
    sequence = build_spin_echo(
        system=system, rf_duration=rf_duration,
        flip_exc_deg=360 * rf_duration * (rf_exc_percent / 100),
        flip_ref_deg=360 * rf_duration * (rf_ref_percent / 100), **timing,
    )
    sequence.set_definition("Name", "spin_echo_raw")
    sequence.set_definition("RFReferenceHzPerUnit", 1.0)
    sequence.set_definition("ExcitationRFAmplitudePercent", rf_exc_percent)
    sequence.set_definition("RefocusingRFAmplitudePercent", rf_ref_percent)
    sequence.set_definition("ShimOffsets_mT_per_m", shims)
    return sequence
