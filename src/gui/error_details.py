"""Compact error summaries with an optional full diagnostic dialog."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QPlainTextEdit,
    QSizePolicy, QStyle, QStyleOptionFrame, QStylePainter, QVBoxLayout, QWidget,
)


def error_summary(message: str) -> str:
    """Return the first line containing diagnostic text."""
    for line in message.splitlines():
        if line.strip():
            return line.strip()
    return ""


class ErrorStatusLabel(QLabel):
    """Show an error on one line without consuming the surrounding layout."""

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._normal_layout: tuple[QSizePolicy, bool] | None = None

    def set_error(self, message: str) -> None:
        if self._normal_layout is None:
            policy = self.sizePolicy()
            self._normal_layout = policy, self.wordWrap()
            self.setWordWrap(False)
            self.setSizePolicy(QSizePolicy.Policy.Ignored, policy.verticalPolicy())
        super().setText(error_summary(message))

    def setText(self, text: str) -> None:
        if self._normal_layout is not None:
            policy, word_wrap = self._normal_layout
            self._normal_layout = None
            self.setSizePolicy(policy)
            self.setWordWrap(word_wrap)
        super().setText(text)

    def clear(self) -> None:
        self.setText("")

    def paintEvent(self, event) -> None:
        if self._normal_layout is None:
            super().paintEvent(event)
            return
        frame = QStyleOptionFrame()
        self.initStyleOption(frame)
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_ShapedFrame, frame)
        margin = self.margin()
        bounds = self.contentsRect().adjusted(margin, 0, -margin, 0)
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, max(0, bounds.width()))
        flags = self.alignment().value | Qt.TextFlag.TextSingleLine.value
        painter.drawItemText(bounds, flags, frame.palette, self.isEnabled(), text, self.foregroundRole())


class _ErrorDetailsDialog(QDialog):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(680, 360)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Error details")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton("Copy details", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(self._copy)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.details)
        layout.addWidget(buttons)

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.details.toPlainText())


def show_error_details(parent: QWidget, message: str, *, title: str = "Error details") -> None:
    dialog = next((child for child in parent.findChildren(
        _ErrorDetailsDialog, options=Qt.FindChildOption.FindDirectChildrenOnly
    ) if child.isVisible()), None)
    if dialog is None:
        dialog = _ErrorDetailsDialog(parent)
    dialog.setWindowTitle(title)
    if dialog.details.toPlainText() != message:
        dialog.details.setPlainText(message)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
