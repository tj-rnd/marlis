"""Acquire a Rabiflops run into MRD and analyze only its reopened windows."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np
from numpy.typing import ArrayLike

from acquisition_run import MrdOutput, run_acquisition
from sequences.fid.rabiflops import (
    RabiflopsAnalysis,
    analyze_rabiflops,
    build_rabiflops,
)
from control_system.interface import Controller, RunOutcome, WindowCallback
from mrd_io import MrdRun, effective_dwell_s, read_mrd


_SEQUENCE = "rabiflops"
_PREFIX = "qa.rabiflops."
_ANALYSIS_VERSION = 1
_AMPLITUDE = _PREFIX + "amplitude_percent"


@dataclass(frozen=True)
class StoredRabiflops:
    path: Path
    outcome: RunOutcome
    analysis: RabiflopsAnalysis | None


def run_rabiflops_mrd(
    controller: Controller,
    path: str | Path,
    *,
    amplitudes_percent: ArrayLike,
    rf_full_scale_hz: float,
    tr: float = 1.0,
    rf_duration: float = 200e-6,
    acq_delay: float = 2e-3,
    n_readout: int = 512,
    dwell: float = 50e-6,
    n_scans: int = 1,
    n_dummies: int = 0,
    freq_offset: float = 0.0,
    integration_width_hz: float = 5000.0,
    phase_width_hz: float = 50_000.0,
    exclude_last: int = 0,
    on_window: WindowCallback | None = None,
) -> StoredRabiflops:
    """Run a single-channel calibration sweep, storing one new binary MRD file.

    The caller supplies the active controller RF scale in Hz. Times are in seconds.
    Controller exceptions propagate after the writer attempts a failed closure.
    """
    percentages = np.asarray(amplitudes_percent)
    if (percentages.ndim != 1 or percentages.size < 2
            or percentages.dtype.kind not in "fiu" or not np.all(np.isfinite(percentages))
            or not np.all(np.diff(percentages.astype(float)) > 0)
            or not 0 < percentages[0] < percentages[-1] <= 100):
        raise ValueError("Supply increasing digital RF amplitudes within digital full scale.")
    percentages = percentages.astype(float)
    if not all(isfinite(x) and x > 0 for x in (rf_full_scale_hz, integration_width_hz, phase_width_hz)):
        raise ValueError("RF full scale and analysis widths must be finite and positive.")
    if type(exclude_last) is not int or not 0 <= exclude_last < len(percentages):
        raise ValueError("Exclusion count must leave at least one measured amplitude.")

    sequence = build_rabiflops(
        system=controller.system, amplitudes_hz=percentages / 100 * rf_full_scale_hz,
        tr=tr, rf_duration=rf_duration, acq_delay=acq_delay, n_readout=n_readout,
        dwell=dwell, n_scans=n_scans, n_dummies=n_dummies,
        freq_offset=freq_offset,
    )
    n_scans = int(n_scans)
    doubles = {
        "rf_full_scale_hz": rf_full_scale_hz,
        "rf_duration_s": rf_duration,
        "tr_s": tr,
        "rf_to_adc_delay_s": acq_delay,
        "requested_dwell_s": dwell,
        "phase_width_hz": phase_width_hz,
        "integration_width_hz": integration_width_hz,
        "frequency_offset_hz": freq_offset,
    }
    integers = {
        "analysis_version": _ANALYSIS_VERSION,
        "scans_per_amplitude": n_scans,
        "samples_per_window": int(n_readout),
        "dummies_per_amplitude": int(n_dummies),
        "exclude_last": exclude_last,
    }
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=_SEQUENCE,
        ),
        sequence_parameters=mrd.SequenceParametersType(t_r=[tr * 1000]),
        user_parameters=mrd.UserParametersType(
            user_parameter_long=[
                mrd.UserParameterLongType(name=_PREFIX + key, value=value)
                for key, value in integers.items()
            ],
            user_parameter_double=[
                mrd.UserParameterDoubleType(name=_PREFIX + key, value=value)
                for key, value in doubles.items()
            ] + [
                mrd.UserParameterDoubleType(name=f"{_AMPLITUDE}.{index}", value=value)
                for index, value in enumerate(percentages)
            ],
        ),
    )

    def counters(index: int) -> mrd.EncodingCounters:
        amplitude, scan = divmod(index, n_scans)
        return mrd.EncodingCounters(set=amplitude, repetition=scan)

    path = Path(path)
    result = run_acquisition(controller, sequence, on_window=on_window, mrd_output=MrdOutput(path, header, counters))
    return StoredRabiflops(path, result.outcome, analyze_rabiflops_mrd(path))


def analyze_rabiflops_mrd(path: str | Path | MrdRun) -> RabiflopsAnalysis | None:
    """Recover analysis inputs from a Rabiflops MRD. Skip failed or unclosed runs."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != _SEQUENCE or not info.measurement_id:
        raise ValueError("This MRD does not identify a FID Rabiflops run.")
    if run.status != "completed":
        return None

    params = run.header.user_parameters
    integers = {p.name: p.value for p in params.user_parameter_long}
    doubles = {p.name: p.value for p in params.user_parameter_double}
    if (len(integers) != len(params.user_parameter_long)
            or len(doubles) != len(params.user_parameter_double)):
        raise ValueError("Duplicate Rabiflops metadata.")
    if integers.get(_PREFIX + "analysis_version") != _ANALYSIS_VERSION:
        raise ValueError("Unsupported Rabiflops analysis version.")
    n_amplitudes = sum(name.startswith(_AMPLITUDE + ".") for name in doubles)
    try:
        percentages = [doubles[f"{_AMPLITUDE}.{i}"] for i in range(n_amplitudes)]
        n_scans = integers[_PREFIX + "scans_per_amplitude"]
        n_samples = integers[_PREFIX + "samples_per_window"]
        analysis_args = {
            name: doubles[_PREFIX + name] for name in ("integration_width_hz", "phase_width_hz")
        }
        analysis_args["rf_duration"] = doubles[_PREFIX + "rf_duration_s"]
        analysis_args["exclude_last"] = integers[_PREFIX + "exclude_last"]
    except KeyError as error:
        raise ValueError(f"Missing Rabiflops metadata: {error}") from error
    if (n_amplitudes < 2 or n_scans < 1 or n_samples < 1
            or n_amplitudes * n_scans != len(run.acquisitions)):
        raise ValueError("Rabiflops dimensions disagree with persisted window count.")

    dwell = effective_dwell_s(run.acquisitions[0])
    for index, acquisition in enumerate(run.acquisitions):
        amplitude, scan = divmod(index, n_scans)
        counters = acquisition.head.idx
        if ((counters.set, counters.repetition) != (amplitude, scan)
                or acquisition.data.shape != (1, n_samples)
                or acquisition.head.channel_order != [0]):
            raise ValueError(f"Unexpected Rabiflops coordinates or shape at ADC window {index}.")
        if effective_dwell_s(acquisition) != dwell:
            raise ValueError("Rabiflops analysis requires a common effective dwell.")
    data = np.stack([window.data[0] for window in run.acquisitions])
    return analyze_rabiflops(
        data.reshape(n_amplitudes, n_scans, n_samples), percentages, dwell_s=dwell, **analysis_args,
    )
