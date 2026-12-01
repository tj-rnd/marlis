"""Display scanner calibration values in their operator-facing units."""

from pathlib import Path
from typing import TYPE_CHECKING

from run_settings import repository_path_text
from scanner.system_settings import ScannerSettings

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget


_PARAMETER_FORMATS = {
    "larmor_hz": ("Larmor frequency", "MHz", 1e6, 6),
    "rf_full_scale_hz": ("RF full scale", "Hz", 1, 4),
    "gradient_full_scale_t_per_m": ("Gradient full scale X / Y / Z", "T/m", 1, 4),
    "shims_mt_per_m": ("Shim offsets X / Y / Z", "mT/m", 1, 4),
}


def _format_profile_value(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def format_scanner_parameter(key: str, value) -> tuple[str, str, str]:
    """Return the display name, formatted value and unit for one scanner parameter."""
    name, unit, divisor, decimals = _PARAMETER_FORMATS[key]
    values = value if isinstance(value, (tuple, list)) else (value,)
    text = " / ".join(_format_profile_value(item / divisor, decimals) for item in values)
    return name, text, unit


def format_calibration_review(key: str, value, *, proposed=None, value_label: str = "Saved") -> str:
    """Format a comparison or a saved value without rounding the input values."""
    name, text, unit = format_scanner_parameter(key, value)
    line = f"{name} · {value_label}: {text} {unit}"
    if proposed is not None:
        _, proposed_text, _ = format_scanner_parameter(key, proposed)
        line += f"  →  Proposed: {proposed_text} {unit}"
    return line


def show_scanner_parameters(parent: "QWidget", scanner: ScannerSettings, *, title: str,
                            profile_path: Path | None = None) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(520)
    form = QFormLayout(dialog)
    fields = []
    for key in _PARAMETER_FORMATS:
        name, text, unit = format_scanner_parameter(key, getattr(scanner, key))
        fields.append((f"{name} ({unit})", text))
    if profile_path is not None:
        fields.append(("Profile path", repository_path_text(profile_path)))
    for name, value in fields:
        label = QLabel(value)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(name, label)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    dialog.exec()
    dialog.deleteLater()
