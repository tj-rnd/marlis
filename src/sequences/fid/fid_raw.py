"""Build a FID with a direct digital transmit amplitude."""

from math import isfinite
from numbers import Real

import numpy as np
import pypulseq as pp


def build_fid_raw(
    *,
    system: pp.Opts,
    rf_amplitude_percent: float = 2.0,
    tr: float = 1.0,
    rf_duration: float = 800e-6,
    acq_delay: float = 2e-3,
    n_readout: int = 512,
    dwell: float = 50e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    tx_phase_deg: float = 0.0,
    shims_mt_per_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> pp.Sequence:
    """Build a FID using a percentage of full-scale digital voltage.

    Times are in seconds, frequency offsets in Hz and phase in degrees.
    RF amplitude is a fraction of digital full scale, expressed as a
    percentage. The Pulseq amplitude is encoded with a nominal reference
    of 1 Hz per full-scale digital unit. Only controllers that explicitly
    support that reference can execute this sequence.
    Static XYZ shims default to zero and are encoded in mT/m for the controller.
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
    if isinstance(rf_amplitude_percent, bool) or not isfinite(rf_amplitude_percent):
        raise ValueError("RF amplitude percent must be finite.")
    if not 0 < rf_amplitude_percent <= 100:
        raise ValueError("RF amplitude must be greater than 0 and at most 100 percent.")

    if not np.all(np.isfinite((rf_duration, freq_offset, tx_phase_deg))):
        raise ValueError("RF duration, frequency offset and phase must be finite.")
    if rf_duration <= 0:
        raise ValueError("RF duration must be positive.")
    rf_raster_steps = rf_duration / system.rf_raster_time
    if not np.isclose(rf_raster_steps, round(rf_raster_steps), rtol=0, atol=1e-6):
        raise ValueError("RF duration must fit the RF raster.")
    for name, count, minimum in (
        ("n_readout", n_readout, 1),
        ("n_scans", n_scans, 1),
        ("n_dummies", n_dummies, 0),
    ):
        is_integer = isinstance(count, (int, np.integer)) and not isinstance(count, (bool, np.bool_))
        if not is_integer or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not np.all(np.isfinite((tr, acq_delay, dwell))):
        raise ValueError("TR, acquisition delay and dwell must be finite.")
    if min(tr, dwell) <= 0 or acq_delay < 0:
        raise ValueError("TR and dwell must be positive. Acquisition delay must be nonnegative.")

    nominal_rf_hz = rf_amplitude_percent / 100.0
    # PyPulseq's block-pulse constructor accepts the area as an angle.
    nominal_angle_deg = 360.0 * nominal_rf_hz * rf_duration
    if not isfinite(nominal_angle_deg):
        raise ValueError("Nominal RF pulse area must be finite.")
    rf = pp.make_block_pulse(
        np.deg2rad(nominal_angle_deg),
        duration=rf_duration,
        delay=system.rf_dead_time,
        freq_offset=freq_offset,
        phase_offset=np.deg2rad(tx_phase_deg),
        system=system,
        use="excitation",
    )

    sequence = pp.Sequence(system)
    adc = pp.make_adc(
        n_readout, dwell=dwell, delay=system.adc_dead_time,
        freq_offset=freq_offset, phase_offset=0.0, system=system,
    )

    preparation_time = 600e-6
    rf_block_duration = pp.calc_duration(rf)
    adc_block_duration = pp.calc_duration(adc)
    rf_recovery_time = rf_block_duration - rf.delay - rf_duration
    delay_before_adc = acq_delay - rf_recovery_time - adc.delay
    if delay_before_adc < -1e-12:
        raise ValueError("Acquisition delay is too short for RF recovery and ADC dead time.")
    delay_before_adc = max(0.0, delay_before_adc)
    shot_duration = preparation_time + rf_block_duration + delay_before_adc + adc_block_duration
    delay_to_next_scan = tr - shot_duration
    if delay_to_next_scan < 0:
        raise ValueError(f"TR is too short. Minimum TR is {shot_duration * 1e3:.6g} ms.")

    for scan in range(-n_dummies, n_scans):
        sequence.add_block(pp.make_delay(preparation_time))
        sequence.add_block(rf)
        if delay_before_adc > 0:
            sequence.add_block(pp.make_delay(delay_before_adc))
        if scan < 0:
            sequence.add_block(pp.make_delay(adc_block_duration))
        else:
            sequence.add_block(adc)
        if delay_to_next_scan > 0:
            sequence.add_block(pp.make_delay(delay_to_next_scan))

    for name, value in {
        "Name": "fid_raw",
        "TR": tr,
        "ReadoutSamples": n_readout,
        "DwellTime": dwell,
        "Scans": n_scans,
        "Dummies": n_dummies,
        "RFDuration": rf_duration,
        "AcquisitionDelay": acq_delay,
        "ADCShift": 0.0,
        "ShimMode": "AcquisitionOffsets",
        "ShimOffsets_mT_per_m": shims,
    }.items():
        sequence.set_definition(name, value)

    ok, errors = sequence.check_timing()
    if not ok:
        raise ValueError(f"Pulseq timing check failed: {errors}")
    sequence.set_definition("RFReferenceHzPerUnit", 1.0)
    sequence.set_definition("RFAmplitudePercent", rf_amplitude_percent)
    return sequence
