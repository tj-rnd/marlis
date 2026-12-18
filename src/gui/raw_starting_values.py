"""Review a Raw acquisition's initial scanner profile values."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

from scanner.system_settings import ScannerSettings

from .profile_view import format_scanner_parameter

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget


@dataclass(frozen=True)
class RawPulse:
    amplitude_percent: float
    duration_s: float

    def estimate_full_scale(self) -> float | None:
        """Estimate full-scale B1 in Hz assuming 90 degrees of excitation."""
        if (not 0 < self.amplitude_percent <= 100 or not isfinite(self.duration_s)
                or self.duration_s <= 0):
            return None
        area = self.duration_s * (self.amplitude_percent / 100)
        if area <= 0:
            return None
        estimate = 0.25 / area
        return estimate if isfinite(estimate) and estimate > 0 else None


@dataclass(frozen=True)
class RawStartingValues:
    larmor_hz: float
    shims_mt_per_m: tuple[float, float, float]
    excitation: RawPulse


def review_raw_starting_values(parent: "QWidget", current: ScannerSettings,
                               values: RawStartingValues) -> dict | None:
    """Let the operator choose which proposed values to save."""
    from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel

    dialog = QDialog(parent)
    dialog.setWindowTitle("Save starting values")
    dialog.setMinimumWidth(520)
    form = QFormLayout(dialog)
    candidates = (
        ("larmor_hz", "saveLarmor", values.larmor_hz),
        ("rf_full_scale_hz", "saveRf", values.excitation.estimate_full_scale()),
        ("shims_mt_per_m", "saveShims", values.shims_mt_per_m),
    )
    fields = []
    for key, object_name, proposed in candidates:
        current_value = getattr(current, key)
        name, old, unit = format_scanner_parameter(key, current_value)
        checkbox = QCheckBox(name)
        checkbox.setObjectName(object_name)
        checkbox.setEnabled(proposed is not None and proposed != current_value)
        comparison = "Unavailable"
        if proposed is not None:
            _, new, _ = format_scanner_parameter(key, proposed)
            comparison = f"{old} {unit} → {new} {unit}"
        form.addRow(checkbox, QLabel(comparison))
        fields.append((key, proposed, checkbox))

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
    save = buttons.button(QDialogButtonBox.StandardButton.Save)
    form.addRow(buttons)

    def update_save():
        save.setEnabled(any(checkbox.isChecked() for _, _, checkbox in fields))

    for _, _, checkbox in fields:
        checkbox.toggled.connect(update_save)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    update_save()
    changes = None
    if dialog.exec() == QDialog.DialogCode.Accepted:
        changes = {key: value for key, value, checkbox in fields if checkbox.isChecked()}
    dialog.deleteLater()
    return changes or None
