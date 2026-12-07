"""Store one Spin Echo Rabiflops run and analyze its reopened windows."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import mrd
import numpy as np

from acquisition_run import MrdOutput, run_acquisition
from control_system.interface import Controller, RunOutcome, WindowCallback
from mrd_io import MrdRun, effective_dwell_s, read_mrd
from sequences.spin_echo.rabiflops_se import (
    EchoRabiflopsAnalysis, _build_calibration, analyze_rabiflops_se,
)


_NAME = "spin_echo_rabiflops"
_PREFIX = "qa.spin_echo_rabiflops."
_AMPLITUDE = _PREFIX + "excitation_percent."


@dataclass(frozen=True)
class StoredEchoRabiflops:
    path: Path
    outcome: RunOutcome
    analysis: EchoRabiflopsAnalysis | None


def run_spin_echo_rabiflops_mrd(
    controller: Controller, path: str | Path, *, on_window: WindowCallback | None = None, **parameters,
) -> StoredEchoRabiflops:
    """Use the controller RF scale to record one sweep."""
    sequence, percentages = _build_calibration(system=controller.system, **parameters)
    definitions = sequence.definitions
    scans = int(definitions["ScansPerAmplitude"])
    doubles = [
        mrd.UserParameterDoubleType(name=_PREFIX + field, value=definitions[key])
        for field, key in (("duration_s", "RFDuration"), ("refocusing_ratio", "RefocusingRatio"))
    ]
    if "RFRefocusingDuration" in definitions:
        doubles.append(mrd.UserParameterDoubleType(
            name=_PREFIX + "refocusing_duration_s", value=definitions["RFRefocusingDuration"],
        ))
    doubles.extend(mrd.UserParameterDoubleType(name=f"{_AMPLITUDE}{i}", value=value)
                   for i, value in enumerate(percentages))
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=_NAME,
        ),
        sequence_parameters=mrd.SequenceParametersType(
            t_r=[definitions["TR"] * 1000], t_e=[definitions["TE"] * 1000],
        ),
        user_parameters=mrd.UserParametersType(
            user_parameter_long=[
                mrd.UserParameterLongType(name=_PREFIX + field, value=int(value))
                for field, value in (("version", 1), ("scans", scans),
                                     ("samples", definitions["ReadoutSamples"]))
            ],
            user_parameter_double=doubles,
        ),
    )

    def counters(index: int) -> mrd.EncodingCounters:
        amplitude, scan = divmod(index, scans)
        return mrd.EncodingCounters(set=amplitude, repetition=scan)

    path = Path(path)
    output = MrdOutput(path, header, counters)
    result = run_acquisition(controller, sequence, on_window=on_window, mrd_output=output)
    return StoredEchoRabiflops(path, result.outcome, analyze_spin_echo_rabiflops_mrd(path))


def analyze_spin_echo_rabiflops_mrd(path: str | Path | MrdRun) -> EchoRabiflopsAnalysis | None:
    """Analyze a completed sweep with the amplitude and RF metadata stored in it."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    if info is None or info.sequence_name != _NAME or not info.measurement_id:
        raise ValueError("This MRD does not identify a Spin Echo Rabiflops run.")
    if run.status != "completed":
        return None
    params = run.header.user_parameters
    integers = {parameter.name: parameter.value for parameter in params.user_parameter_long}
    doubles = {parameter.name: parameter.value for parameter in params.user_parameter_double}
    if (len(integers) != len(params.user_parameter_long)
            or len(doubles) != len(params.user_parameter_double)
            or integers.get(_PREFIX + "version") != 1):
        raise ValueError("Invalid Spin Echo Rabiflops metadata.")
    count = sum(name.startswith(_AMPLITUDE) for name in doubles)
    try:
        percentages = [doubles[f"{_AMPLITUDE}{i}"] for i in range(count)]
        scans = integers[_PREFIX + "scans"]
        samples = integers[_PREFIX + "samples"]
        duration = doubles[_PREFIX + "duration_s"]
        ratio = doubles[_PREFIX + "refocusing_ratio"]
    except KeyError as error:
        raise ValueError(f"Missing Spin Echo Rabiflops metadata: {error}") from error
    if count < 2 or min(samples, scans) < 1 or len(run.acquisitions) != count * scans:
        raise ValueError("Spin Echo Rabiflops dimensions disagree with the recorded windows.")
    dwell = effective_dwell_s(run.acquisitions[0])
    for index, adc in enumerate(run.acquisitions):
        if ((adc.head.idx.set, adc.head.idx.repetition) != divmod(index, scans)
                or adc.data.shape != (1, samples) or adc.head.channel_order != [0]
                or effective_dwell_s(adc) != dwell):
            raise ValueError("Inconsistent Spin Echo Rabiflops window metadata.")
    windows = np.stack([adc.data[0] for adc in run.acquisitions]).reshape(count, scans, samples)
    return analyze_rabiflops_se(
        windows, percentages, rf_duration=duration, refocusing_ratio=ratio,
        refocusing_duration=doubles.get(_PREFIX + "refocusing_duration_s"),
    )
