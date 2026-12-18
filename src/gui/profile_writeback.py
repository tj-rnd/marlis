"""Persist scanner settings while preserving the original TOML."""

from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import tomlkit

from scanner.system_settings import ScannerSettings, load_scanner_settings


def _snapshot(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _manual_document(path: Path, snapshot: bytes | None) -> tuple:
    try:
        document = tomlkit.parse((snapshot or b"").decode("utf-8"))
    except (UnicodeError, tomlkit.exceptions.TOMLKitError) as error:
        raise ValueError(f"Could not read the scanner profile at {path}. Fix its TOML and reopen the editor. {error}") from error
    scanner = document.unwrap().get("scanner", {})
    if not isinstance(scanner, dict):
        raise ValueError(f"The [scanner] section in {path} must be a TOML table. Fix it and reopen the editor.")
    unsupported = scanner.keys() - ScannerSettings.__dataclass_fields__.keys()
    if unsupported:
        raise ValueError(f"Unsupported keys in [scanner] in {path}: {', '.join(sorted(unsupported))}. "
                         "Fix the TOML and reopen the editor.")
    for key, value in scanner.items():
        if isinstance(value, dict) or (
            isinstance(value, list) and (len(value) > 3 or any(isinstance(item, (list, dict)) for item in value))
        ):
            raise ValueError(f"Unsupported value for {key} in {path}. Fix the TOML and reopen the editor.")
    return document, scanner


def read_manual_profile(path: Path) -> tuple[bytes | None, dict]:
    """Read the exact bytes and available scanner fields without requiring a valid profile."""
    snapshot = _snapshot(path)
    _, scanner = _manual_document(path, snapshot)
    return snapshot, scanner


def save_calibration(path: Path, *, expected: bytes, changes: dict) -> None:
    if not changes:
        raise ValueError("No calibration fields were supplied.")
    if _snapshot(path) != expected:
        raise ValueError("The scanner profile changed since the run. Run the sequence again before saving.")
    settings = load_scanner_settings(path)
    updated = replace(settings, **changes)
    document, scanner = _manual_document(path, expected)
    _save_profile(path, expected, document, scanner, updated, changes,
                  "The scanner profile changed before saving. Run the sequence again.")


def save_manual_profile(path: Path, *, expected: bytes | None, changes: dict) -> ScannerSettings:
    conflict = "The scanner profile changed since the editor opened. Reopen it before saving."
    if _snapshot(path) != expected:
        raise ValueError(conflict)
    document, scanner = _manual_document(path, expected)
    updated = ScannerSettings(**(scanner | changes))
    return _save_profile(path, expected, document, scanner, updated, changes, conflict)


def _same_number(old, new) -> bool:
    return type(old) in (int, float) and old == new


def _save_profile(path: Path, expected: bytes | None, document, original: dict, updated: ScannerSettings,
                  changes: dict, conflict: str) -> ScannerSettings:
    if "scanner" not in document:
        document.add("scanner", tomlkit.table())
    scanner = document["scanner"]
    for key in changes:
        value = getattr(updated, key)
        old = original.get(key)
        if isinstance(value, tuple) and isinstance(old, list):
            for index, number in enumerate(value):
                if index == len(scanner[key]):
                    scanner[key].append(number)
                elif not _same_number(old[index], number):
                    scanner[key][index] = number
        elif not _same_number(old, value):
            scanner[key] = list(value) if isinstance(value, tuple) else value
    contents = tomlkit.dumps(document).encode("utf-8")
    if contents == expected:
        return updated

    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        stored = load_scanner_settings(temporary)
        if _snapshot(path) != expected:
            raise ValueError(conflict)
        if expected is not None:
            os.replace(temporary, path)
        else:
            try:
                # A first save must fail if another editor just created the target.
                if os.name == "nt":
                    os.rename(temporary, path)
                else:
                    os.link(temporary, path)
            except FileExistsError as error:
                raise ValueError(conflict) from error
        return stored
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
