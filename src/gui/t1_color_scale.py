"""Display-only color scale settings for quantitative maps."""

from dataclasses import dataclass
from math import isfinite
from sys import float_info

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout


@dataclass(frozen=True)
class T1ColorScale:
    """Store a relative or fixed display range in milliseconds."""

    percent: float = 80.0
    manual_limits_ms: tuple[float, float] | None = None

    def __post_init__(self):
        if not isfinite(self.percent) or not 0 < self.percent <= 100:
            raise ValueError("Enter a percentage greater than 0 and at most 100.")
        if self.manual_limits_ms is not None:
            minimum, maximum = self.manual_limits_ms
            if not (isfinite(minimum) and isfinite(maximum) and 0 <= minimum < maximum):
                raise ValueError("Enter a nonnegative minimum below the maximum.")

    def limits(self, maximum_ms: float) -> tuple[float, float]:
        if self.manual_limits_ms is not None:
            return self.manual_limits_ms
        if not isfinite(maximum_ms) or maximum_ms <= 0:
            return 0.0, 1.0
        upper = maximum_ms * (self.percent / 100)
        return 0.0, upper or 1.0


class _ColorScaleDialog(QDialog):
    def __init__(self, limits, parent, *, quantity, prefix, unit, lower_bound):
        super().__init__(parent)
        self.setWindowTitle(f"{quantity} color scale")
        self.setModal(True)
        self._unit = unit
        self._minimum = _number_field(f"{prefix}ColorScaleMinimum", lower_bound, float_info.max, f" {unit}")
        self._maximum = _number_field(f"{prefix}ColorScaleMaximum", lower_bound, float_info.max, f" {unit}")
        minimum, maximum = limits
        self._minimum.setValue(minimum)
        self._maximum.setValue(maximum)
        self._form = QFormLayout()
        self._form.addRow("Minimum", self._minimum)
        self._form.addRow("Maximum", self._maximum)

        self._preview = QLabel()
        self._preview.setTextFormat(Qt.TextFormat.PlainText)
        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.setObjectName(f"{prefix}ColorScaleButtons")
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(self._form)
        layout.addWidget(self._preview)
        layout.addWidget(self._buttons)
        for field in (self._minimum, self._maximum):
            field.valueChanged.connect(self._update_preview)

    def limits(self) -> tuple[float, float]:
        low, high = self._minimum.value(), self._maximum.value()
        if not (isfinite(low) and isfinite(high) and low < high):
            raise ValueError("Enter a minimum below the maximum.")
        if not isfinite(high - low):
            raise ValueError("Enter limits with a finite difference.")
        return low, high

    def accept(self):
        if self._buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled():
            super().accept()

    def _update_preview(self):
        valid = True
        try:
            low, high = self.limits()
        except ValueError as error:
            valid = False
            self._preview.setText(str(error))
        else:
            self._preview.setText(f"Displayed range  {low:.6g}–{high:.6g} {self._unit}")
        self._buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(valid)


ADC_COLOR_UNIT = "× 10⁻³ mm²/s"


class AdcColorScaleDialog(_ColorScaleDialog):
    """Edit ADC limits in the units displayed on the colorbar."""

    def __init__(self, limits: tuple[float, float], parent=None):
        super().__init__(limits, parent, quantity="ADC", prefix="adc", unit=ADC_COLOR_UNIT,
                         lower_bound=-float_info.max)
        self._update_preview()


class T1ColorScaleDialog(_ColorScaleDialog):
    """Edit window settings for the current relaxometry map display."""

    def __init__(self, maximum_ms: float, scale: T1ColorScale, parent=None, *, quantity: str = "T₁"):
        prefix = "t2" if quantity == "T₂" else "t1"
        super().__init__(scale.limits(maximum_ms), parent, quantity=quantity, prefix=prefix, unit="ms", lower_bound=0)
        self._maximum_ms = maximum_ms
        self._mode = QComboBox()
        self._mode.setObjectName(f"{prefix}ColorScaleMode")
        self._mode.addItems(("Percent of maximum", "Manual (ms)"))
        self._mode.setCurrentIndex(int(scale.manual_limits_ms is not None))
        self._percent = _number_field(f"{prefix}ColorScalePercent", 0.01, 100, " %", decimals=2)
        self._percent.setValue(scale.percent)
        self._percent.setToolTip(f"Percentage of the largest finite {quantity} estimate in the volume.")
        self._form.insertRow(0, "Mode", self._mode)
        self._form.insertRow(1, "Upper limit", self._percent)
        self._mode.currentIndexChanged.connect(self._update_preview)
        self._percent.valueChanged.connect(self._update_preview)
        self._update_preview()

    def scale(self) -> T1ColorScale:
        manual = super().limits() if self._mode.currentIndex() else None
        return T1ColorScale(self._percent.value(), manual)

    def limits(self) -> tuple[float, float]:
        return self.scale().limits(self._maximum_ms)

    def _update_preview(self):
        manual = self._mode.currentIndex() == 1
        self._form.setRowVisible(self._percent, not manual)
        self._form.setRowVisible(self._minimum, manual)
        self._form.setRowVisible(self._maximum, manual)
        super()._update_preview()


def _number_field(name: str, minimum: float, maximum: float, suffix: str, *, decimals: int = 3):
    field = QDoubleSpinBox()
    field.setObjectName(name)
    field.setDecimals(decimals)
    field.setRange(minimum, maximum)
    field.setSuffix(suffix)
    field.setKeyboardTracking(False)
    return field
