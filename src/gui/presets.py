"""Store named sequence parameter snapshots in shareable TOML files."""

from dataclasses import dataclass, field, replace
from hashlib import sha256
import os
from pathlib import Path
import re
from stat import S_ISREG
from tempfile import NamedTemporaryFile
import tomllib

import tomlkit


PRESETS_DIRECTORY = Path(__file__).resolve().parents[2] / "params"
_VERSION = 1


@dataclass(frozen=True)
class _PresetSource:
    path: Path
    identity: tuple[int, int, int, int]
    digest: bytes


@dataclass(frozen=True)
class Preset:
    name: str
    workflow_id: str
    parameters: dict[str, str]
    _source: _PresetSource | None = field(default=None, compare=False, repr=False)


def _checked_preset(name, workflow_id, parameters) -> Preset:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Enter a preset name.")
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("The preset must identify its sequence or routine.")
    if not isinstance(parameters, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in parameters.items()
    ):
        raise ValueError("Preset parameters must have names and text values.")
    return Preset(name.strip(), workflow_id.strip(), parameters.copy())


def _file_identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _read_preset(path: Path) -> Preset:
    with path.open("rb") as source:
        identity = _file_identity(os.fstat(source.fileno()))
        content = source.read()
        if _file_identity(os.fstat(source.fileno())) != identity:
            raise ValueError("The preset file changed while it was being read.")
    document = tomllib.loads(content.decode("utf-8"))
    if type(document.get("version")) is not int or document["version"] != _VERSION:
        raise ValueError("Unsupported preset format version.")
    preset = _checked_preset(document.get("name"), document.get("workflow_id"), document.get("parameters"))
    return replace(preset, _source=_PresetSource(path, identity, sha256(content).digest()))


def load_presets(directory: Path) -> tuple[list[Preset], list[str]]:
    """Read available presets while reporting files that could not be loaded."""
    try:
        paths = sorted(directory.resolve(strict=True).iterdir())
    except FileNotFoundError:
        return [], []
    except OSError as error:
        return [], [f"Could not list saved presets: {error}"]

    presets = {}
    errors = []
    for path in paths:
        if path.suffix.lower() != ".toml":
            continue
        try:
            preset = _read_preset(path)
            key = preset.name.casefold()
            if key in presets:
                raise ValueError(f"Duplicate preset name: {preset.name}.")
        except (OSError, ValueError) as error:
            errors.append(f"{path.name}: {error}")
        else:
            presets[key] = preset
    return [presets[key] for key in sorted(presets)], errors


def delete_preset(directory: Path, preset: Preset) -> None:
    """Delete the exact TOML from a snapshot returned by `load_presets`."""
    source = preset._source
    if source is None:
        raise ValueError("Select a preset from the saved list before deleting.")
    try:
        if source.path.parent != directory.resolve(strict=True):
            raise ValueError("The selected preset belongs to a different folder.")
        initial = source.path.lstat()
        if not S_ISREG(initial.st_mode):
            raise ValueError("The selected preset must be a regular TOML file.")
        changed = "The saved preset changed. Review it before deleting."
        if _file_identity(initial) != source.identity:
            raise ValueError(changed)
        try:
            current = _read_preset(source.path)
        except ValueError as error:
            raise ValueError(changed) from error
        final = source.path.lstat()
        if (current != preset or current._source != source
                or not S_ISREG(final.st_mode) or _file_identity(final) != source.identity):
            raise ValueError(changed)
        source.path.unlink()
    except FileNotFoundError as error:
        raise ValueError("The selected preset file is no longer available.") from error


def save_preset(directory: Path, preset: Preset) -> None:
    """Publish a new preset atomically without replacing an existing file."""
    preset = _checked_preset(preset.name, preset.workflow_id, preset.parameters)
    directory.mkdir(parents=True, exist_ok=True)
    key = preset.name.casefold()
    saved, _ = load_presets(directory)
    if any(item.name.casefold() == key for item in saved):
        raise ValueError(f"A preset named {preset.name} already exists.")

    slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-")[:32] or "preset"
    identifier = sha256(key.encode("utf-8")).hexdigest()[:16]
    destination = directory / f"{slug}-{identifier}.toml"
    document = {
        "version": _VERSION,
        "name": preset.name,
        "workflow_id": preset.workflow_id,
        "parameters": preset.parameters,
    }
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=directory,
                                prefix=".preset-", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(tomlkit.dumps(document))
            output.flush()
            os.fsync(output.fileno())
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
    except FileExistsError as error:
        raise ValueError(f"A preset file for {preset.name} already exists.") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
