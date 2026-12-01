"""Write receiver noise data with the inputs needed to replay its analysis."""

from pathlib import Path
from uuid import uuid4

import mrd
from pypulseq import Sequence

from acquisition_run import Acquisition, MrdOutput, run_acquisition
from control_system.interface import Controller, WindowCallback
from sequences.noise.noise import DEFAULT_LNA_GAIN_DB


def run_noise_mrd(
    controller: Controller, path: Path, *, sequence: Sequence, sample_to_uv: float,
    fit_order: int | None = None, lna_gain_db: float = DEFAULT_LNA_GAIN_DB, experiment_name: str | None = None,
    on_window: WindowCallback | None = None,
) -> Acquisition:
    name = sequence.definitions.get("Name")
    if name not in ("noise", "noise_profile") or (name == "noise_profile") != (fit_order is not None):
        raise ValueError("Supply a matching receiver noise sequence and analysis configuration.")
    values = {"sample_to_uv": sample_to_uv}
    if fit_order is None:
        values.update(lna_gain_db=lna_gain_db, temperature_k=293.0, resistance_ohm=50.0)
    header = mrd.Header(
        measurement_information=mrd.MeasurementInformationType(
            measurement_id=str(uuid4()), sequence_name=name, series_description=experiment_name,
        ),
        sequence_parameters=mrd.SequenceParametersType(t_r=[sequence.definitions["TR"] * 1000]),
        user_parameters=mrd.UserParametersType(
            user_parameter_double=[
                mrd.UserParameterDoubleType(name=f"qa.noise.{key}", value=value) for key, value in values.items()
            ],
            user_parameter_long=[] if fit_order is None else [
                mrd.UserParameterLongType(name="qa.noise.fit_order", value=fit_order),
            ],
        ),
    )
    return run_acquisition(controller, sequence, on_window=on_window, mrd_output=MrdOutput(path, header))
