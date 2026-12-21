"""Store and replay a single DWI image and its nominal diffusion encoding."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from acquisition_run import Acquisition
from control_system.interface import Controller, WindowCallback
from mrd_io import MrdRun, read_mrd
from sequences.dwi.dwi import DwiPlan
from sequences.rare.rare import RareReconstruction

from .rare_mrd import _reconstruct_cartesian_mrd, _run_cartesian_mrd


_ENCODING = "qa.dwi.encoding"


@dataclass(frozen=True)
class DwiEncoding:
    phase_indices: NDArray[np.int_]
    b_matrices_s_per_mm2: NDArray[np.float64]
    echo_times_s: NDArray[np.float64]
    preparation_b_s_per_mm2: float
    diffusion_direction_xyz: tuple[float, float, float]
    model: str


def run_dwi_mrd(
    controller: Controller,
    path: str | Path,
    *,
    plan: DwiPlan,
    on_window: WindowCallback | None = None,
) -> Acquisition:
    """Write raw windows, nominal k-vectors and the per-phase-line diffusion table."""
    definitions = plan.sequence.definitions
    image_rows = plan.window_order[(plan.window_order[:, 0] == 2) & (plan.window_order[:, 1] == 0)]
    if plan.b_matrices_s_per_mm2.shape != (len(image_rows), 3, 3) or plan.echo_times_s.shape != (len(image_rows),):
        raise ValueError("The diffusion table must match the first average's image lines.")
    encoding = {
        "version": 1,
        "phase_indices_ph2_ph1": image_rows[:, 2:].tolist(),
        "b_matrices_xyz_s_per_mm2": plan.b_matrices_s_per_mm2.tolist(),
        "echo_times_s": plan.echo_times_s.tolist(),
        "preparation_b_s_per_mm2": definitions["PreparationB_s_per_mm2"],
        "direction_xyz": definitions["DiffusionDirection"].tolist(),
        "amplitude_mt_per_m": definitions["DiffusionAmplitude_mT_per_m"],
        "flat_s": definitions["DiffusionFlatTime"],
        "ramp_s": definitions["DiffusionRampTime"],
        "separation_s": definitions["DiffusionSeparation"],
        "preparation_te_s": definitions["PreparationTE"],
        "model": definitions["BModel"],
    }
    extra_parameters = {_ENCODING: json.dumps(encoding, separators=(",", ":"), allow_nan=False)}
    return _run_cartesian_mrd(
        controller, path, plan=plan, sequence_name="dwi", on_window=on_window,
        extra_parameters=extra_parameters,
    )


def reconstruct_dwi_mrd(
    path: str | Path | MrdRun, *, allow_partial: bool = False,
) -> RareReconstruction | None:
    """Reconstruct the acquired DWI image on its Cartesian grid."""
    return _reconstruct_cartesian_mrd(path, sequence_name="dwi", allow_partial=allow_partial)


def read_dwi_encoding_mrd(path: str | Path | MrdRun) -> DwiEncoding:
    """Return nominal diffusion encoding for the planned [ph2, ph1] lines."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    params = run.header.user_parameters
    if info is None or info.sequence_name != "dwi" or params is None or len(run.header.encoding) != 1:
        raise ValueError("This MRD does not identify a DWI acquisition.")
    records = [p.value for p in params.user_parameter_string if p.name == _ENCODING]
    if len(records) != 1:
        raise ValueError("The MRD must contain one DWI encoding table.")
    try:
        metadata = json.loads(records[0])
        indices = np.asarray(metadata["phase_indices_ph2_ph1"])
        matrices = np.asarray(metadata["b_matrices_xyz_s_per_mm2"], dtype=float)
        times = np.asarray(metadata["echo_times_s"], dtype=float)
        preparation_b = float(metadata["preparation_b_s_per_mm2"])
        direction = np.asarray(metadata["direction_xyz"], dtype=float)
        model = metadata["model"]
        version = metadata["version"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid DWI encoding table.") from error

    matrix_size = run.header.encoding[0].encoded_space.matrix_size
    if (version != 1 or indices.ndim != 2 or indices.shape[1] != 2 or not len(indices)
            or indices.dtype.kind not in "iu" or np.any(indices < 0)
            or np.any(indices >= (matrix_size.z, matrix_size.y))
            or len(np.unique(indices, axis=0)) != len(indices)
            or matrices.shape != (len(indices), 3, 3) or times.shape != (len(indices),)
            or not np.all(np.isfinite(matrices)) or not np.all(np.isfinite(times)) or np.any(times <= 0)
            or direction.shape != (3,) or not np.isclose(np.linalg.norm(direction), 1)
            or not np.isfinite(preparation_b) or preparation_b < 0 or not isinstance(model, str)):
        raise ValueError("Invalid DWI encoding table dimensions or values.")
    return DwiEncoding(indices, matrices, times, preparation_b, tuple(direction.tolist()), model)
