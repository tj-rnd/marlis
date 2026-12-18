"""Load local MaRCoS settings and resolve the scanner profile."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import tomllib
from typing import TYPE_CHECKING

from pypulseq import Opts
from scanner.system_settings import DEFAULT_SCANNER_PROFILE, ScannerSettings, load_scanner_settings

if TYPE_CHECKING:
    from marcos_client.marcos_config import MarcosConfig


DEFAULT_MARCOS_CONFIG = Path(__file__).resolve().parents[3] / "config" / "control_system_marcos.toml"


@dataclass(frozen=True)
class MarcosSettings:
    host: str
    port: int
    gradient_board: str
    fpga_clock_mhz: float
    gpa_current_per_volt: float
    gradient_update_msps: float
    gpa_channel_offset_us: float
    tx_warmup_us: float
    gradient_delay_us: float
    shim_start_us: float
    shim_settle_us: float
    end_buffer_us: float
    oversampling: int
    fir_factor: int
    margin_points: int
    cic_delay_points: int
    decimation_mode: str
    set_cic_shift: bool
    adc_mv_per_unit: float
    adc_phase_sign: int
    socket_timeout_s: float
    transfer_mode: str = "whole"

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("Set marcos.host to the scanner address.")
        object.__setattr__(self, "host", self.host.strip())
        if self.gradient_board not in ("gpa-fhdo", "ocra1"):
            raise ValueError("gradient_board must be gpa-fhdo or ocra1.")
        if not isinstance(self.transfer_mode, str) or self.transfer_mode not in ("whole", "tx_streaming"):
            raise ValueError('marcos.transfer_mode must be "whole" or "tx_streaming".')
        for name, minimum in (
            ("port", 1), ("oversampling", 1), ("fir_factor", 1),
            ("margin_points", 0), ("cic_delay_points", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.port > 65535 or self.oversampling % self.fir_factor:
            raise ValueError("Invalid port or FIR factor that does not divide oversampling.")
        if (self.decimation_mode not in ("Normal", "PETRA")
                or type(self.adc_phase_sign) is not int or self.adc_phase_sign not in (-1, 1)
                or type(self.set_cic_shift) is not bool):
            raise ValueError("Invalid receiver mode, ADC phase sign or CIC shift flag.")
        for name in (
            "fpga_clock_mhz", "gpa_current_per_volt", "gradient_update_msps",
            "adc_mv_per_unit", "socket_timeout_s",
        ):
            _number(name, getattr(self, name), positive=True)
        for name in (
            "gpa_channel_offset_us", "tx_warmup_us", "gradient_delay_us",
            "shim_start_us", "shim_settle_us", "end_buffer_us",
        ):
            _number(name, getattr(self, name))
        if self.shim_start_us < self.gradient_delay_us:
            raise ValueError("shim_start_us must allow gradient delay compensation.")


def _number(name: str, value: float, *, positive: bool = False) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid value for {name}.")


def make_marcos_config(settings: MarcosSettings) -> "MarcosConfig":
    """Build the same client configuration for initialization and acquisition."""
    from marcos_client.marcos_config import MarcosConfig

    return MarcosConfig(
        ip_address=settings.host, port=settings.port, grad_board=settings.gradient_board,
        fpga_clk_freq_MHz=settings.fpga_clock_mhz,
        gpa_fhdo_current_per_volt=settings.gpa_current_per_volt,
    )


def _read_config(path: Path | None) -> tuple[Path, dict]:
    path = DEFAULT_MARCOS_CONFIG if path is None else path
    if not path.is_file():
        raise ValueError(f"Missing MaRCoS configuration: {path}. Copy config/examples/control_system_marcos.toml.")
    try:
        with path.open("rb") as source:
            return path, tomllib.load(source)
    except ValueError as error:
        raise ValueError(f"Invalid MaRCoS settings in {path}: {error}") from error


def _read_settings(path: Path | None) -> tuple[Path, dict, Opts]:
    path, sections = _read_config(path)
    try:
        system = Opts(**sections["pulseq"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid MaRCoS settings in {path}: {error}") from error
    return path, sections, system


def load_pulseq_system(path: Path | None = None) -> Opts:
    """Read the same timing and gradient options as acquisition uses."""
    _, _, system = _read_settings(path)
    return system


def _hardware_settings(path: Path, sections: dict) -> tuple[MarcosSettings, dict]:
    try:
        values = dict(sections["marcos"])
        legacy = {key: values.pop(key) for key in ScannerSettings.__dataclass_fields__ if key in values}
        return MarcosSettings(**values), legacy
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid MaRCoS settings in {path}: {error}") from error


def load_hardware_settings(path: Path | None = None) -> MarcosSettings:
    """Read the controller settings needed to start its server."""
    path, sections = _read_config(path)
    hardware, _ = _hardware_settings(path, sections)
    return hardware


def load_settings(
    path: Path | None = None, *, scanner_path: Path | None = None,
) -> tuple[MarcosSettings, Opts, ScannerSettings]:
    path, sections, system = _read_settings(path)
    hardware, legacy = _hardware_settings(path, sections)
    try:
        if legacy:
            conflict = "Move the physical calibration fields out of [marcos] to use a scanner profile."
            if scanner_path is not None:
                raise ValueError(conflict)
            if DEFAULT_SCANNER_PROFILE.exists():
                with DEFAULT_SCANNER_PROFILE.open("rb") as source:
                    profile = tomllib.load(source)
                if profile not in ({}, {"scanner": {}}):
                    raise ValueError(conflict)
            return hardware, system, ScannerSettings(**legacy)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid MaRCoS settings in {path}: {error}") from error
    return hardware, system, load_scanner_settings(scanner_path)
