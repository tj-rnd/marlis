"""Initial, in-memory contracts for REDEEM processing blocks.

Arrays are copied on construction and marked read-only to protect inputs from
accidental in-place processing. No precision conversion, normalization, or file
access occurs here. Metadata mappings are shallow copies: nested metadata must
be treated as read-only by callers. Method parameter schemas will be introduced
with the corresponding implementations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _snapshot(value: ArrayLike, ndim: int, name: str, *, complex_only: bool = False) -> NDArray:
    array = np.asarray(value)
    if array.ndim != ndim or any(length == 0 for length in array.shape):
        raise ValueError(f"{name} must be a nonempty {ndim}D array")
    if array.dtype.kind not in ("c" if complex_only else "iufc"):
        expected = "complex" if complex_only else "real or complex numeric"
        raise ValueError(f"{name} must contain {expected} data")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    copied = array.copy()
    copied.setflags(write=False)
    return copied


def _mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError("Metadata and parameter mappings must have string keys")
    return MappingProxyType(dict(value))


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True, eq=False, kw_only=True)
class ImageGeometry:
    """Regular volume geometry, with distances in millimeters.

    ``affine_xyz_to_world_mm`` maps voxel indices ``[x, y, z, 1]`` to world
    coordinates, although image arrays are stored in ``(z, y, x)`` order.
    ``world_frame`` must identify the convention, e.g. ``LPS`` or ``RAS``.
    Use ``None`` geometry when unknown; never insert an identity as a guess.
    Irregular slice geometry needs a future, explicit representation.
    """

    affine_xyz_to_world_mm: NDArray
    world_frame: str

    def __post_init__(self) -> None:
        affine = _snapshot(self.affine_xyz_to_world_mm, 2, "Geometry affine")
        if affine.shape != (4, 4) or np.iscomplexobj(affine):
            raise ValueError("Geometry affine must be a real 4 by 4 matrix")
        if not np.array_equal(affine[3], [0, 0, 0, 1]):
            raise ValueError("Geometry affine must have homogeneous last row [0, 0, 0, 1]")
        if np.linalg.matrix_rank(affine[:3, :3].astype(np.float64)) != 3:
            raise ValueError("Geometry affine must have three independent spatial axes")
        _label(self.world_frame, "World frame")
        object.__setattr__(self, "affine_xyz_to_world_mm", affine)


@dataclass(frozen=True, eq=False, kw_only=True)
class ImageVolume:
    """One finite image in ``(z, y, x)``, retaining its brightness scale.

    Representation defaults to ``complex`` or ``real`` according to dtype.
    Declare ``magnitude`` explicitly to preserve that origin. Magnitude input
    is real and nonnegative; it has no recovered imaginary signal or phase.
    The contract preserves dtype and does not convert inputs to SNR units.
    """

    data: NDArray
    units: str = "brightness"
    representation: Literal["complex", "real", "magnitude"] | None = None
    geometry: ImageGeometry | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = _snapshot(self.data, 3, "Image")
        representation = self.representation
        if representation is None:
            representation = "complex" if np.iscomplexobj(data) else "real"
        if representation not in ("complex", "real", "magnitude"):
            raise ValueError("Unknown image representation")
        if (representation == "complex") != np.iscomplexobj(data):
            raise ValueError("Image representation must agree with real/complex dtype")
        if representation == "magnitude" and np.any(data < 0):
            raise ValueError("Magnitude images must be nonnegative")
        if self.geometry is not None and not isinstance(self.geometry, ImageGeometry):
            raise TypeError("Image geometry must be ImageGeometry or None")
        _label(self.units, "Image units")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "representation", representation)
        object.__setattr__(self, "metadata", _mapping(self.metadata))


@dataclass(frozen=True, eq=False, kw_only=True)
class CartesianKSpace:
    """Single-coil, single-encoding, single-volume Cartesian k-space.

    Data have shape ``(z, y, x)``; measured support is an explicit boolean
    ``(z, y)`` mask. An acquired line can contain only zero values. Unacquired
    lines must contain zeros, never unknown values disguised as acquisitions.
    """

    data: NDArray
    measured_mask: NDArray
    geometry: ImageGeometry | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = _snapshot(self.data, 3, "K-space", complex_only=True)
        mask = np.asarray(self.measured_mask)
        if mask.dtype != np.bool_ or mask.shape != data.shape[:2]:
            raise ValueError("Measured mask must be boolean with shape (z, y)")
        if not mask.any():
            raise ValueError("Measured support cannot be empty")
        if np.any(data[~mask] != 0):
            raise ValueError("Unacquired k-space lines must be zero")
        if self.geometry is not None and not isinstance(self.geometry, ImageGeometry):
            raise TypeError("K-space geometry must be ImageGeometry or None")
        mask = mask.copy()
        mask.setflags(write=False)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "measured_mask", mask)
        object.__setattr__(self, "metadata", _mapping(self.metadata))


@dataclass(frozen=True, eq=False, kw_only=True)
class NoiseMeasurements:
    """Raw complex readouts ``(measurement, x)`` with source identity.

    Presence of this bundle does not establish matched RF-off provenance;
    calibration must check the acquisition metadata and explicit selection.
    """

    readouts: NDArray
    source_id: str
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        readouts = _snapshot(self.readouts, 2, "Noise readouts", complex_only=True)
        _label(self.source_id, "Noise source identity")
        object.__setattr__(self, "readouts", readouts)
        object.__setattr__(self, "metadata", _mapping(self.metadata))


@dataclass(frozen=True, eq=False, kw_only=True)
class InputData:
    """Sources available to a workflow, without loading files.

    Acquisition is either validated Cartesian arrays or an MRD path for a
    future reader. File format is not inferred from its extension here.
    """

    acquisition: CartesianKSpace | Path | None = None
    image: ImageVolume | None = None
    noise: NoiseMeasurements | None = None

    def __post_init__(self) -> None:
        if self.acquisition is None and self.image is None:
            raise ValueError("Supply an acquisition, an image, or both")
        if self.acquisition is not None and not isinstance(self.acquisition, (CartesianKSpace, Path)):
            raise TypeError("Acquisition must be CartesianKSpace, pathlib.Path, or None")
        if self.image is not None and not isinstance(self.image, ImageVolume):
            raise TypeError("Image must be ImageVolume or None")
        if self.noise is not None and not isinstance(self.noise, NoiseMeasurements):
            raise TypeError("Noise must be NoiseMeasurements or None")


@dataclass(frozen=True, kw_only=True)
class MethodSettings:
    """Named method and its own parameter bundle, not a capability claim.

    Method-specific names and parameters are checked by the future method
    implementation. Constructing a request does not run or install a method.
    """

    method: str
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _label(self.method, "Method")
        object.__setattr__(self, "parameters", _mapping(self.parameters))


@dataclass(frozen=True, eq=False, kw_only=True)
class ProcessingRequest:
    """Initial source selection and method contracts; no processing occurs.

    ``reconstruct=None`` resolves from the selected source. Acquisition-only
    requests reconstruct by default; image-only requests use that image.
    Both sources require an explicit ``image_source``. This initial request
    describes one image path, not two independently processed branches.

    Denoising/normalization are disabled when their settings are ``None``.
    QC, execution, and export bundles will acquire typed contracts when those
    blocks are implemented; they are not generic unvalidated dictionaries here.
    """

    source: InputData
    image_source: Literal["provided", "reconstructed"] | None = None
    reconstruct: bool | None = None
    reconstruction: MethodSettings = field(default_factory=lambda: MethodSettings(method="fft"))
    denoising: MethodSettings | None = None
    normalization: MethodSettings | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, InputData):
            raise TypeError("Source must be InputData")
        if self.reconstruct is not None and type(self.reconstruct) is not bool:
            raise TypeError("Reconstruct must be bool or None")
        for name in ("reconstruction", "denoising", "normalization"):
            settings = getattr(self, name)
            if (settings is None and name == "reconstruction") or (
                settings is not None and not isinstance(settings, MethodSettings)
            ):
                raise TypeError(f"{name} must be MethodSettings" + (" or None" if name != "reconstruction" else ""))
        has_acquisition = self.source.acquisition is not None
        has_image = self.source.image is not None
        selected = self.image_source
        if selected is None:
            if has_acquisition and has_image:
                raise ValueError("Both sources supplied: explicitly select image_source")
            selected = "reconstructed" if has_acquisition else "provided"
        if selected not in ("provided", "reconstructed"):
            raise ValueError("image_source must be provided or reconstructed")
        if selected == "provided" and not has_image:
            raise ValueError("Provided image source requires an image")
        if selected == "reconstructed" and not has_acquisition:
            raise ValueError("Reconstructed image source requires an acquisition")
        reconstruct = selected == "reconstructed" if self.reconstruct is None else self.reconstruct
        if reconstruct != (selected == "reconstructed"):
            raise ValueError("Reconstruct must agree with the selected image source")
        object.__setattr__(self, "image_source", selected)
        object.__setattr__(self, "reconstruct", reconstruct)


def _same_grid(first: ImageVolume, second: ImageVolume) -> bool:
    if first.data.shape != second.data.shape:
        return False
    a, b = first.geometry, second.geometry
    if a is None or b is None:
        return a is b
    return a.world_frame == b.world_frame and np.array_equal(
        a.affine_xyz_to_world_mm, b.affine_xyz_to_world_mm
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class DenoisingPair:
    """Exact prepared input and output, in matching units on the same grid.

    ImageVolume snapshots protect the saved input from accidental mutation.
    This contract cannot verify a remote worker's returned-input identity;
    the standalone SNRAware adapter performs that check before constructing it.
    """

    input_image: ImageVolume
    output_image: ImageVolume

    def __post_init__(self) -> None:
        if not isinstance(self.input_image, ImageVolume) or not isinstance(self.output_image, ImageVolume):
            raise TypeError("Denoising pair requires ImageVolume input and output")
        if not _same_grid(self.input_image, self.output_image):
            raise ValueError("Denoising pair must use the same grid and geometry")
        if self.input_image.units != self.output_image.units:
            raise ValueError("Denoising pair must have matching units")


@dataclass(frozen=True, kw_only=True)
class QCRecord:
    """Availability of a QC product; detailed metric schemas come later."""

    status: Literal["available", "unavailable", "undefined"]
    values: Mapping[str, object] = field(default_factory=dict)
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("available", "unavailable", "undefined"):
            raise ValueError("Unknown QC status")
        if self.status != "available":
            _label(self.reason, "Reason for unavailable/undefined QC")
            if self.values:
                raise ValueError("Unavailable/undefined QC cannot contain measured values")
        elif self.reason is not None:
            raise ValueError("Available QC uses values; reserve reason for unavailable/undefined QC")
        object.__setattr__(self, "values", _mapping(self.values))


@dataclass(frozen=True, eq=False, kw_only=True)
class ProcessingResult:
    """Completed image products, with an optional inference pair and QC.

    Non-denoised brightness units may differ from the normalized inference
    pair, but their spatial grid must match. No QC is computed by construction.
    Execution/failure and export records will be specified with those blocks.
    """

    non_denoised: ImageVolume
    denoising_pair: DenoisingPair | None = None
    qc: Mapping[str, QCRecord] = field(default_factory=dict)
    provenance: Mapping[str, object] = field(default_factory=dict)
    measured_mask: NDArray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.non_denoised, ImageVolume):
            raise TypeError("Non-denoised result must be ImageVolume")
        if self.measured_mask is not None:
            mask = np.asarray(self.measured_mask)
            if mask.dtype != np.bool_ or mask.shape != self.non_denoised.data.shape[:2] or not mask.any():
                raise ValueError("Result measured mask must be nonempty boolean support with shape (z, y)")
            mask = mask.copy()
            mask.setflags(write=False)
            object.__setattr__(self, "measured_mask", mask)
        if self.denoising_pair is not None:
            if not isinstance(self.denoising_pair, DenoisingPair):
                raise TypeError("Denoising pair must be DenoisingPair or None")
            if not _same_grid(self.non_denoised, self.denoising_pair.input_image):
                raise ValueError("Non-denoised image and denoising pair must use the same grid")
        qc = _mapping(self.qc)
        if any(not isinstance(value, QCRecord) for value in qc.values()):
            raise TypeError("QC products must be QCRecord instances")
        object.__setattr__(self, "qc", qc)
        object.__setattr__(self, "provenance", _mapping(self.provenance))

