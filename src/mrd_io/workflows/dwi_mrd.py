"""Store and replay a single DWI image and its nominal diffusion encoding."""

from collections.abc import Iterator
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import mrd
import numpy as np
from numpy.typing import NDArray

from acquisition_run import Acquisition
from control_system.interface import Controller, WindowCallback
from mrd_io import MrdRun, effective_dwell_s, read_mrd
from sequences.dwi.dwi import DwiPlan
from sequences.rare.rare import RareReconstruction

from .rare_mrd import _NAVIGATION_FLAG, _PREFIX, _reconstruct_cartesian_mrd, _run_cartesian_mrd


_ENCODING = "qa.dwi.encoding"
_NAVIGATORS = "qa.dwi.navigators.v1"


@dataclass(frozen=True)
class DwiEncoding:
    phase_indices: NDArray[np.int_]
    b_matrices_s_per_mm2: NDArray[np.float64]
    echo_times_s: NDArray[np.float64]
    preparation_b_s_per_mm2: float
    diffusion_direction_xyz: tuple[float, float, float]
    model: str


@dataclass(frozen=True)
class DwiNavigators:
    """Received navigator windows from one DWI image, including a partial final shot.

    Navigator rows have (kind, average, shot, slot) with kind 3 for image shots
    and 4 for dummies. Image rows have (average, shot, ph2, ph1). ADC indices
    refer to the unfiltered MRD acquisition stream. All indices are zero-based.
    Trajectory coordinates are ordered (readout, phase 1, phase 2).
    """

    samples: NDArray[np.complex64]
    trajectories_cycles_per_m: NDArray[np.float32]
    window_order: NDArray[np.int_]
    window_indices: NDArray[np.int_]
    phase_steps: NDArray[np.int_]
    echo_times_s: NDArray[np.float64]
    image_windows_per_shot: NDArray[np.int_]
    image_window_order: NDArray[np.int_]
    image_window_indices: NDArray[np.int_]
    dwell_s: float | None
    status: Literal["completed", "failed", "unclosed"]


@dataclass(frozen=True)
class _NavigatorLayout:
    phase_steps: NDArray[np.int_]
    echo_times_s: NDArray[np.float64]
    image_windows_per_shot: NDArray[np.int_]
    dummy_shots_per_average: int
    noise_windows: int

    def window_count(self, averages: int) -> int:
        slots = len(self.phase_steps)
        dummy_windows = self.dummy_shots_per_average * (int(self.image_windows_per_shot[0]) + slots)
        image_windows = int(self.image_windows_per_shot.sum()) + len(self.image_windows_per_shot) * slots
        return self.noise_windows + averages * (dummy_windows + image_windows)

    def windows(
        self, image_indices: NDArray[np.int_], averages: int,
    ) -> Iterator[tuple[tuple[int, int, int, int], int | None]]:
        """Yield acquired row definitions and the owning image shot, where applicable."""
        boundaries = np.r_[0, self.image_windows_per_shot.cumsum()]
        slots = range(len(self.phase_steps))
        for _ in range(self.noise_windows):
            yield (0, -1, -1, -1), None
        for average in range(averages):
            for shot in range(self.dummy_shots_per_average):
                for ph2, ph1 in image_indices[:boundaries[1]]:
                    yield (1, average, int(ph2), int(ph1)), None
                for slot in slots:
                    yield (4, average, shot, slot), None
            for shot, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                for ph2, ph1 in image_indices[start:stop]:
                    yield (2, average, int(ph2), int(ph1)), shot
                for slot in slots:
                    yield (3, average, shot, slot), None


def _navigator_layout(metadata: dict, image_line_count: int) -> _NavigatorLayout:
    try:
        version = metadata["version"]
        steps = np.asarray(metadata["phase_steps_ph1_ph2"])
        times = np.asarray(metadata["echo_times_s"], dtype=float)
        counts = np.asarray(metadata["image_windows_per_shot"])
        dummies = metadata["dummy_shots_per_average"]
        noise = metadata["noise_windows"]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid DWI navigator table.") from error
    if (version != 1 or steps.ndim != 2 or steps.shape[1] != 2 or not len(steps) or steps.dtype.kind != "i"
            or times.shape != (len(steps),) or not np.all(np.isfinite(times)) or times[0] <= 0
            or np.any(np.diff(times) <= 0) or counts.ndim != 1 or not len(counts) or counts.dtype.kind not in "iu"
            or np.any(counts <= 0) or counts.sum() != image_line_count
            or type(dummies) is not int or dummies < 0 or type(noise) is not int or noise < 0):
        raise ValueError("Invalid DWI navigator table dimensions or values.")
    return _NavigatorLayout(steps, times, counts, dummies, noise)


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
    has_navigators = "NavigatorPhaseSteps" in definitions
    if has_navigators:
        navigator_metadata = {
            "version": 1,
            "phase_steps_ph1_ph2": np.asarray(definitions["NavigatorPhaseSteps"]).reshape(-1, 2).tolist(),
            "echo_times_s": np.asarray(definitions["NavigatorEchoTimes"], dtype=float).tolist(),
            "image_windows_per_shot": np.asarray(definitions["ImageWindowsPerShot"]).tolist(),
            "dummy_shots_per_average": int(definitions["Dummies"]),
            "noise_windows": int(definitions["NoiseWindows"]),
        }
        layout = _navigator_layout(navigator_metadata, len(image_rows))
        averages = int(definitions["Averages"])
        if (len(plan.window_order) != layout.window_count(averages)
                or any(not np.array_equal(row, expected) for row, (expected, _) in zip(
                    plan.window_order, layout.windows(image_rows[:, 2:], averages), strict=True))):
            raise ValueError("The DWI navigator table does not match the planned ADC windows.")
        extra_parameters[_NAVIGATORS] = json.dumps(navigator_metadata, separators=(",", ":"), allow_nan=False)
    elif np.any(np.isin(plan.window_order[:, 0], (3, 4))):
        raise ValueError("The DWI plan has navigator windows without navigator metadata.")
    return _run_cartesian_mrd(
        controller, path, plan=plan, sequence_name="dwi", on_window=on_window,
        extra_parameters=extra_parameters, has_navigators=has_navigators,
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



def read_dwi_navigators_mrd(path: str | Path | MrdRun) -> DwiNavigators | None:
    """Read acquired navigator data and its image-shot linkage, if navigation was enabled."""
    run = path if isinstance(path, MrdRun) else read_mrd(path)
    info = run.header.measurement_information
    params = run.header.user_parameters
    if info is None or info.sequence_name != "dwi" or params is None or len(run.header.encoding) != 1:
        raise ValueError("This MRD does not identify a DWI acquisition.")
    records = [p.value for p in params.user_parameter_string if p.name == _NAVIGATORS]
    if not records and not any(adc.head.flags & _NAVIGATION_FLAG for adc in run.acquisitions):
        return None
    if len(records) != 1:
        raise ValueError("The MRD must contain one DWI navigator table.")
    try:
        metadata = json.loads(records[0])
    except ValueError as error:
        raise ValueError("Invalid DWI navigator table.") from error
    averages = [p.value for p in params.user_parameter_long if p.name == _PREFIX + "averages"]
    if len(averages) != 1 or type(averages[0]) is not int or averages[0] < 1:
        raise ValueError("Invalid DWI navigator average count.")
    image_indices = read_dwi_encoding_mrd(run).phase_indices
    layout = _navigator_layout(metadata, len(image_indices))
    expected = layout.window_count(averages[0])
    if len(run.acquisitions) > expected or (run.status == "completed" and len(run.acquisitions) != expected):
        raise ValueError("Unexpected DWI navigator MRD window count.")

    readout_count = run.header.encoding[0].encoded_space.matrix_size.x
    nav_rows, nav_indices, samples, trajectories = [], [], [], []
    image_rows, image_window_indices = [], []
    dwell = None
    flags_by_kind = (
        mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT, mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA,
        mrd.AcquisitionFlags(0), _NAVIGATION_FLAG, _NAVIGATION_FLAG | mrd.AcquisitionFlags.IS_DUMMYSCAN_DATA,
    )
    role_flags = flags_by_kind[0] | flags_by_kind[4]
    for index, (adc, (row, image_shot)) in enumerate(zip(
        run.acquisitions, layout.windows(image_indices, averages[0]),
    )):
        kind, average, first, second = row
        idx = adc.head.idx
        if adc.head.flags & role_flags != flags_by_kind[kind]:
            raise ValueError("A DWI MRD window role does not match the navigator table.")
        if kind == 2:
            if idx is None or (idx.average, idx.kspace_encode_step_2, idx.kspace_encode_step_1) != row[1:]:
                raise ValueError("A DWI image window does not match the navigator shot layout.")
            image_rows.append((average, image_shot, first, second))
            image_window_indices.append(index)
        elif kind in (3, 4):
            if (idx is None or (idx.average, idx.repetition, idx.contrast) != row[1:]
                    or adc.data.shape != (1, readout_count) or not np.all(np.isfinite(adc.data))
                    or adc.trajectory is None or adc.trajectory.shape != (3, readout_count)
                    or not np.all(np.isfinite(adc.trajectory))):
                raise ValueError("Invalid DWI navigator window counters, samples or trajectory.")
            window_dwell = effective_dwell_s(adc)
            if dwell is not None and dwell != window_dwell:
                raise ValueError("DWI navigator windows must share one effective dwell.")
            dwell = window_dwell
            nav_rows.append(row)
            nav_indices.append(index)
            samples.append(adc.data[0])
            trajectories.append(adc.trajectory)
    return DwiNavigators(
        samples=np.asarray(samples, dtype=np.complex64).reshape(-1, readout_count),
        trajectories_cycles_per_m=np.asarray(trajectories, dtype=np.float32).reshape(-1, 3, readout_count),
        window_order=np.asarray(nav_rows, dtype=int).reshape(-1, 4),
        window_indices=np.asarray(nav_indices, dtype=int),
        phase_steps=layout.phase_steps,
        echo_times_s=layout.echo_times_s,
        image_windows_per_shot=layout.image_windows_per_shot,
        image_window_order=np.asarray(image_rows, dtype=int).reshape(-1, 4),
        image_window_indices=np.asarray(image_window_indices, dtype=int),
        dwell_s=dwell,
        status=run.status,
    )
