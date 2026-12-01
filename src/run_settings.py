"""Read general acquisition choices independently of a scanner or controller."""

from dataclasses import dataclass
from os.path import normpath
from pathlib import Path, PureWindowsPath
import tomllib


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_CONFIG = _PROJECT_ROOT / "config" / "run.toml"


@dataclass(frozen=True)
class RunSettings:
    controller: str = "example"
    data_dir: Path | None = None
    experiment_name: str = ""


def resolve_repository_path(path: Path | str) -> Path:
    """Keep native absolute paths and resolve relative paths from the repository root."""
    location = Path(path).expanduser()
    if location.is_absolute():
        return location
    if location.anchor or PureWindowsPath(location).anchor:
        raise ValueError("Use a native absolute path or a repository-relative path.")
    return (_PROJECT_ROOT / location).resolve()


def repository_path_text(path: Path) -> str:
    """Represent a repository path portably and an external path in full."""
    location = Path(normpath(resolve_repository_path(path)))
    if location.is_relative_to(_PROJECT_ROOT):
        return location.relative_to(_PROJECT_ROOT).as_posix()
    return str(location)


def load_run_settings(path: Path | None = None) -> RunSettings:
    """Resolve output paths against the repository root when relative."""
    if path is None:
        path = DEFAULT_RUN_CONFIG
        if not path.exists():
            return RunSettings()
    try:
        with path.open("rb") as source:
            sections = tomllib.load(source)
        run = sections.get("run", {})
        output = sections.get("output", {})
        if not isinstance(run, dict) or not isinstance(output, dict):
            raise ValueError("run and output must be TOML tables.")
        controller = run.get("controller", "example")
        data_dir = output.get("data_dir", "")
        experiment_name = output.get("experiment_name", "")
        if not isinstance(controller, str) or not controller.strip():
            raise ValueError("run.controller must be a controller name.")
        if not isinstance(data_dir, str):
            raise ValueError("output.data_dir must be a path string.")
        if not isinstance(experiment_name, str):
            raise ValueError("output.experiment_name must be text.")
        destination = resolve_repository_path(data_dir) if data_dir else None
        return RunSettings(controller.strip(), destination, experiment_name)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid run configuration in {path}: {error}") from error
