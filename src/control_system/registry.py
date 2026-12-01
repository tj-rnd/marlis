"""Select a controller by name and load only its own dependencies."""

from pathlib import Path

from control_system.interface import Controller


def create_controller(
    name: str, settings: Path | None = None, *, scanner_profile: Path | None = None,
) -> Controller:
    if name == "example":
        from control_system.example.adapter import ExampleAdapter

        if settings is not None or scanner_profile is not None:
            raise ValueError("The example controller uses built-in synthetic settings.")
        return ExampleAdapter()

    if name == "marcos":
        from control_system.marcos.adapter import MarcosAdapter
        from control_system.marcos.settings import load_settings

        return MarcosAdapter(load_settings(settings, scanner_path=scanner_profile))

    raise ValueError(f"Unknown control system: {name!r}.")
