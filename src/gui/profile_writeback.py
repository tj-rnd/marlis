"""Persist accepted calibration fields while preserving the scanner TOML."""

from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import tomlkit

from scanner.system_settings import load_scanner_settings


def save_calibration(path: Path, *, expected: bytes, changes: dict) -> None:
    if not changes:
        raise ValueError("No calibration fields were supplied.")
    if path.read_bytes() != expected:
        raise ValueError("The scanner profile changed since the run. Run the calibration again before saving.")
    settings = load_scanner_settings(path)
    replace(settings, **changes)
    document = tomlkit.parse(expected.decode("utf-8"))
    for key, value in changes.items():
        document["scanner"][key] = list(value) if isinstance(value, tuple) else value
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(tomlkit.dumps(document).encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        if path.read_bytes() != expected:
            raise ValueError("The scanner profile changed before saving. Run the calibration again.")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
