"""Write a complete Find Larmor search as one grouped MRD."""

from collections.abc import Callable
from dataclasses import replace
from math import isfinite
from pathlib import Path
import struct
from typing import Literal
from uuid import uuid4

import mrd

from acquisition_run import Acquisition, run_acquisition
from control_system.interface import Controller, WindowCallback
from mrd_io import MrdWriter
from sequences.fid.find_larmor import FindLarmorCalibration, run_find_larmor
from sequences.spin_echo.find_larmor_se import run_find_larmor_se
from sequences.spin_echo.spin_echo import DEFAULT_RF_DURATION_S


_SEARCHES = {"find_larmor": run_find_larmor, "spin_echo_find_larmor": run_find_larmor_se}
_PREFIX = "qa.find_larmor."


def run_find_larmor_mrd(
    controller: Controller,
    path: Path,
    *,
    sequence_name: str,
    reference_frequency_hz: float,
    spectrum_to_rf_sign: Literal[-1, 1],
    n_acquisitions: int = 2,
    n_scans: int = 1,
    on_window: WindowCallback | None = None,
    on_iteration: Callable[[int, Acquisition], None] | None = None,
    **sequence_parameters,
) -> FindLarmorCalibration:
    """Archive each iteration after receiving its effective RX frequency.

    Already received windows are also written if an iteration fails or raises.
    Each returned iteration identifies the same MRD path.
    """
    search = _SEARCHES.get(sequence_name)
    if search is None:
        raise ValueError(f"Unsupported Find Larmor sequence {sequence_name!r}.")
    if type(n_acquisitions) is not int or n_acquisitions < 2 or type(n_scans) is not int or n_scans < 1:
        raise ValueError("Find Larmor requires at least two acquisitions and one scan per acquisition.")
    durations = {}
    if sequence_name == "spin_echo_find_larmor" and sequence_parameters.get("double_refocus_duration", False):
        duration = sequence_parameters.get("rf_duration", DEFAULT_RF_DURATION_S)
        durations = {"excitation_duration_s": duration, "refocusing_duration_s": 2 * duration}
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=sequence_name,
        ),
        user_parameters=mrd.UserParametersType(
            user_parameter_long=[
                mrd.UserParameterLongType(name=_PREFIX + key, value=value)
                for key, value in (
                    ("version", 1), ("iterations", n_acquisitions), ("scans_per_iteration", n_scans),
                    ("spectrum_to_rf_sign", spectrum_to_rf_sign),
                )
            ],
            user_parameter_double=[
                mrd.UserParameterDoubleType(name=_PREFIX + "reference_frequency_hz", value=reference_frequency_hz),
                *(mrd.UserParameterDoubleType(name=_PREFIX + key, value=value)
                  for key, value in durations.items()),
            ],
            user_parameter_string=[
                mrd.UserParameterStringType(
                    name=_PREFIX + "adc_metadata",
                    value="idx.set: zero-based iteration; idx.repetition: zero-based scan within iteration; "
                          "user_int[2:4]: requested offset (Hz); user_int[4:6]: effective RX frequency (Hz), "
                          "omitted if unavailable. Both frequencies are IEEE754 binary64, high then low signed int32.",
                ),
            ],
        ),
    )

    iteration = 0
    with MrdWriter(path, header, expected_windows=None) as writer:
        writer.plan_windows(n_acquisitions * n_scans)

        def acquire(sequence):
            nonlocal iteration
            requested_offset = next(
                block.adc.freq_offset for index in sequence.block_events
                if (block := sequence.get_block(index)).adc is not None
            )
            words = struct.unpack(">2i", struct.pack(">d", requested_offset))
            received = []
            result = None

            def receive(window):
                received.append(window)
                if on_window is not None:
                    on_window(window)

            try:
                result = run_acquisition(controller, sequence, on_window=receive)
            finally:
                frequency = result.outcome.effective_rx_frequency_hz if result is not None else None
                if frequency is not None and isfinite(frequency) and frequency > 0:
                    words += struct.unpack(">2i", struct.pack(">d", frequency))
                for window in received:
                    writer.append_window(
                        iteration * n_scans + window.index, window.samples[None, :], dwell_s=window.dwell_s,
                        counters=mrd.EncodingCounters(set=iteration, repetition=window.index), extra_user_int=words,
                    )

            result = replace(result, mrd_path=path)
            if result.outcome.status != "completed":
                detail = result.outcome.detail or "Find Larmor acquisition failed."
                raise RuntimeError(f"{detail} Partial MRD: {path.name}")
            if on_iteration is not None:
                on_iteration(iteration, result)
            iteration += 1
            return result

        calibration = search(
            acquire, system=controller.system, reference_frequency_hz=reference_frequency_hz,
            spectrum_to_rf_sign=spectrum_to_rf_sign, n_acquisitions=n_acquisitions,
            n_scans=n_scans, **sequence_parameters,
        )
        writer.finish("completed")
    return calibration
