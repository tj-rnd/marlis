"""Display and edit scanner calibration in the operator-facing units."""

from collections.abc import Callable
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import TYPE_CHECKING

from run_settings import repository_path_text
from scanner.system_settings import ScannerSettings

from .profile_writeback import read_manual_profile, save_manual_profile

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget


_PARAMETER_FORMATS = {
    "larmor_hz": ("Larmor frequency", "MHz", 1_000_000, 6),
    "rf_full_scale_hz": ("RF full scale", "Hz", 1, 4),
    "gradient_full_scale_t_per_m": ("Gradient full scale X / Y / Z", "T/m", 1, 4),
    "shims_mt_per_m": ("Shim offsets X / Y / Z", "mT/m", 1, 4),
}
_PARAMETER_EXAMPLES = {
    "larmor_hz": "3",
    "rf_full_scale_hz": "1500",
    "gradient_full_scale_t_per_m": "0.02",
    "shims_mt_per_m": "0",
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


def _plain_label(value):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def show_scanner_parameters(parent: "QWidget", scanner: ScannerSettings, *, title: str,
                            profile_path: Path | None = None,
                            can_edit: Callable[[], bool] | None = None) -> None:
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(520)
    form = QFormLayout(dialog)
    labels = {}
    for key in _PARAMETER_FORMATS:
        name, text, unit = format_scanner_parameter(key, getattr(scanner, key))
        labels[key] = _plain_label(text)
        form.addRow(f"{name} ({unit})", labels[key])
    if profile_path is not None:
        form.addRow("Profile path", _plain_label(repository_path_text(profile_path)))

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    if profile_path is not None and can_edit is not None:
        edit = buttons.addButton("Edit parameters", QDialogButtonBox.ButtonRole.ActionRole)
        edit.setObjectName("editScannerParameters")
        edit.setEnabled(can_edit())
        edit.setToolTip("Wait for the current acquisition to finish." if not edit.isEnabled() else "")

        def edit_parameters():
            updated = edit_scanner_parameters(dialog, profile_path, can_save=can_edit)
            if updated is not None:
                for key, label in labels.items():
                    _, text, _ = format_scanner_parameter(key, getattr(updated, key))
                    label.setText(text)

        edit.clicked.connect(edit_parameters)
    form.addRow(buttons)
    dialog.exec()
    dialog.deleteLater()


def edit_scanner_parameters(parent: "QWidget", path: Path, *,
                            can_save: Callable[[], bool]) -> ScannerSettings | None:
    """Open the editor for an existing, partial or missing local profile."""
    from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLineEdit, QMessageBox

    title = "Edit scanner parameters"
    if not can_save():
        QMessageBox.warning(parent, title, "Wait for the current acquisition to finish.")
        return None
    try:
        snapshot, scanner = read_manual_profile(path)
    except (OSError, ValueError) as error:
        QMessageBox.warning(parent, title, str(error))
        return None

    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(520)
    form = QFormLayout(dialog)
    form.addRow("Profile path", _plain_label(repository_path_text(path)))
    fields = {}
    for key, (name, unit, divisor, _) in _PARAMETER_FORMATS.items():
        value = scanner.get(key)
        vector = key in ("gradient_full_scale_t_per_m", "shims_mt_per_m")
        if vector:
            populated = value if isinstance(value, list) else []
            components = zip("XYZ", (*populated, *([None] * (3 - len(populated)))), strict=True)
        else:
            components = (("", value),)
        fields[key] = []
        for axis, component in components:
            label = f"{name.removesuffix(' X / Y / Z')} {axis}" if vector else name
            label = f"{label} ({unit})"
            text = ""
            if type(component) in (float, int):
                text = str(Decimal(str(component)) / divisor) if divisor != 1 else str(component)
            field = QLineEdit(text)
            field.setPlaceholderText(f"e.g. {_PARAMETER_EXAMPLES[key]}")
            field.setAccessibleName(label)
            field.setObjectName(f"{key}_{axis.lower()}" if vector else key)
            form.addRow(label, field)
            fields[key].append((field, text, component))

    error_label = _plain_label("")
    error_label.setObjectName("scannerProfileError")
    error_label.hide()
    form.addRow(error_label)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    saved = None

    def save():
        nonlocal saved
        if not can_save():
            error_label.setText("Wait for the current acquisition to finish.")
            error_label.show()
            return
        try:
            saved = save_manual_profile(path, expected=snapshot, changes=_edited_values(fields))
        except (OSError, TypeError, ValueError) as error:
            error_label.setText(str(error))
            error_label.show()
            return
        dialog.accept()

    buttons.accepted.connect(save)
    dialog.exec()
    dialog.deleteLater()
    return saved


def _edited_values(fields) -> dict:
    parameters = {}
    for key, entries in fields.items():
        divisor = _PARAMETER_FORMATS[key][2]
        values = []
        for field, initial, component in entries:
            text = field.text().strip()
            if not text:
                raise ValueError(f"{field.accessibleName()} is required.")
            if text == initial:
                values.append(component)
                continue
            try:
                values.append(float(Decimal(text) * divisor))
            except (DecimalException, ValueError, OverflowError) as error:
                raise ValueError(f"{field.accessibleName()} must be a number.") from error
        parameters[key] = tuple(values) if len(values) > 1 else values[0]
    return parameters
