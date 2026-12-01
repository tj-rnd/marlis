"""Install local configuration for opening the desktop and previewing sequences."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit


def _write_missing(path: Path, contents: bytes) -> None:
    """Publish a complete file while preserving a concurrently created one."""
    with TemporaryDirectory(prefix=".qa-config-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_bytes(contents)
        try:
            if os.name == "nt":
                staged.rename(path)
            else:
                path.hardlink_to(staged)
        except FileExistsError:
            pass


def initialize_gui_config(repo_root: Path) -> None:
    """Seed missing run and controller TOMLs from the repository examples."""
    config_directory = repo_root / "config"
    examples = config_directory / "examples"
    controller_path = config_directory / "control_system_marcos.toml"
    if not (controller_path.exists() or controller_path.is_symlink()):
        _write_missing(controller_path, (examples / controller_path.name).read_bytes())

    run_path = config_directory / "run.toml"
    if not (run_path.exists() or run_path.is_symlink()):
        run = tomlkit.parse((examples / run_path.name).read_text(encoding="utf-8"))
        run["run"]["controller"] = "marcos"
        _write_missing(run_path, tomlkit.dumps(run).encode("utf-8"))


if __name__ == "__main__":
    initialize_gui_config(Path(__file__).resolve().parents[2])
