"""Read accepted physical calibration values independently of the controller."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import tomllib


DEFAULT_SCANNER_PROFILE = Path(__file__).resolve().parents[2] / "config" / "scanner.toml"


@dataclass(frozen=True)
class ScannerSettings:
    larmor_hz: float
    rf_full_scale_hz: float
    gradient_full_scale_t_per_m: tuple[float, float, float]
    shims_mt_per_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        for name in ("larmor_hz", "rf_full_scale_hz"):
            _validate_number(name, getattr(self, name), positive=True)
        for name in ("gradient_full_scale_t_per_m", "shims_mt_per_m"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(values) != 3:
                raise ValueError(f"{name} must contain X, Y and Z values.")
            for value in values:
                _validate_number(name, value, positive=(name == "gradient_full_scale_t_per_m"))
            object.__setattr__(self, name, tuple(values))


def _validate_number(name: str, value: float, *, positive: bool) -> None:
    if type(value) not in (int, float) or not isfinite(value) or (positive and value <= 0):
        requirement = "positive and finite" if positive else "finite"
        raise ValueError(f"{name} must be {requirement}.")


def load_scanner_settings(path: Path | None = None) -> ScannerSettings:
    path = DEFAULT_SCANNER_PROFILE if path is None else path
    if not path.is_file():
        raise ValueError(f"Missing scanner profile: {path}. Copy config/examples/scanner.toml and fill it in.")
    try:
        with path.open("rb") as source:
            return ScannerSettings(**tomllib.load(source)["scanner"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid scanner profile in {path}: {error}") from error
