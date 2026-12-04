"""Display the operator inputs recorded for a historical acquisition."""

from dataclasses import dataclass

import mrd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QFrame, QLabel, QScrollArea, QVBoxLayout, QWidget

from mrd_io.session import workflow_inputs

from .catalog import EXTERNAL_FILE, PRESET_WORKFLOWS
from .preset_legacy import external_pulseq_identity, recover_legacy_inputs


@dataclass(frozen=True)
class AcquisitionParameters:
    rows: tuple[tuple[str, str], ...]
    note: str = ""


def acquisition_parameters(header: mrd.Header) -> AcquisitionParameters:
    """Read archived inputs without substituting present-day form defaults."""
    unavailable = AcquisitionParameters((), "No acquisition parameters are available in this MRD.")
    try:
        stored = workflow_inputs(header)
    except ValueError:
        return AcquisitionParameters((), "The acquisition parameter snapshot in this MRD is invalid.")

    if stored is None:
        try:
            workflow_id, values = recover_legacy_inputs(header, PRESET_WORKFLOWS)
        except ValueError:
            return unavailable
        note = "Only parameters recorded in this older MRD are shown."
    else:
        workflow_id, values = stored.workflow_id, stored.parameters.copy()
        note = ""

    if workflow_id == EXTERNAL_FILE.preset_id:
        values.pop("seq_file", None)
        try:
            name, _ = external_pulseq_identity(header)
        except ValueError:
            pass
        else:
            values["seq_file"] = name

    workflow = PRESET_WORKFLOWS.get(workflow_id)
    rows = []
    if workflow is not None:
        for parameter in workflow.parameters:
            if parameter.key in values:
                rows.append((parameter.label, values.pop(parameter.key)))
    rows.extend(values.items())
    return AcquisitionParameters(tuple(rows), note) if rows else unavailable


def _text_label(text: str, *, selectable: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                      | Qt.TextInteractionFlag.TextSelectableByKeyboard)
    return label


def show_acquisition_parameters(parent: QWidget, parameters: AcquisitionParameters) -> None:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Acquisition parameters")
    dialog.setMinimumWidth(480)
    layout = QVBoxLayout(dialog)
    if parameters.note:
        layout.addWidget(_text_label(parameters.note))
    if parameters.rows:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        form = QFormLayout(content)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for name, value in parameters.rows:
            label = _text_label(value, selectable=True)
            label.setAccessibleName(name)
            form.addRow(_text_label(name), label)
        scroll.setWidget(content)
        layout.addWidget(scroll)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(560, min(570, 92 + 27 * len(parameters.rows)))
    dialog.exec()
    dialog.deleteLater()
