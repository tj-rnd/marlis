"""Pending run snapshots and queue controls for the acquisition window."""

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from run_settings import RunSettings

from .error_details import error_summary, show_error_details
from .workflows import Values, Workflow


_MRD_ROLE = Qt.ItemDataRole.UserRole + 1
_DETAIL_ROLE = Qt.ItemDataRole.UserRole + 2


@dataclass(frozen=True)
class QueuedRun:
    workflow: Workflow
    values: Values
    parameter_text: dict[str, str]
    settings: RunSettings
    pause_for_calibration: bool
    snraware: bool = False
    estimate_s: float | None = None
    preset_name: str | None = None
    snraware_resource: str | None = None

    @property
    def label(self) -> str:
        name = f"{self.workflow.family} · {self.workflow.name}"
        if self.preset_name is not None:
            name += f" · {self.preset_name}"
        source = self.values.get("seq_file")
        if isinstance(source, str):
            scans = self.values["n_scans"]
            unit = "scan" if scans == 1 else "scans"
            return f"{name} · {Path(source).name} ({scans} {unit})"
        return name


@dataclass(frozen=True)
class InterruptedRun:
    job: QueuedRun
    status: str
    detail: str
    mrd_path: Path | None


class QueuePanel(QWidget):
    remove_requested = Signal(int)
    clear_interrupted_requested = Signal()
    continue_requested = Signal()
    open_requested = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.estimate_label = QLabel()
        self.estimate_label.setToolTip("Estimated acquisition time. Preparation, I/O, analysis and queue pauses add time.")
        self.estimate_label.hide()
        self.items = QTreeWidget()
        self.items.setAccessibleName("Execution queue")
        self.items.setHeaderLabels(["Sequence / routine", "Status", "Output"])
        self.items.setRootIsDecorated(False)
        self.items.setMinimumHeight(72)
        self.items.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.items.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.message = QLabel()
        self.remove_button = QPushButton("Remove")
        self.details_button = QPushButton("Error details")
        self.clear_button = QPushButton("Clear interrupted")
        self.clear_button.setToolTip("Remove failed and stopped entries from the queue.")
        self.clear_button.setEnabled(False)
        self.continue_button = QPushButton("Resume queue")
        controls = QHBoxLayout()
        controls.addWidget(self.message, 1)
        controls.addWidget(self.continue_button)
        controls.addWidget(self.details_button)
        controls.addWidget(self.remove_button)
        controls.addWidget(self.clear_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.estimate_label)
        layout.addWidget(self.items)
        layout.addLayout(controls)
        self.items.itemSelectionChanged.connect(self._update_actions)
        self.items.itemActivated.connect(self._open_mrd)
        self.remove_button.clicked.connect(self._remove_selected)
        self.details_button.clicked.connect(self._show_selected_details)
        self.details_button.hide()
        self.clear_button.clicked.connect(self.clear_interrupted_requested)
        self.continue_button.clicked.connect(self.continue_requested)

    def set_estimate(self, text: str):
        if text != self.estimate_label.text():
            self.estimate_label.setText(text)
            self.estimate_label.setVisible(bool(text))

    def update_queue(self, active: QueuedRun | None, pending: list[QueuedRun], hold: str | None,
                     interrupted: list[InterruptedRun], *, board_ready: bool):
        selected = self._selected_index()
        with QSignalBlocker(self.items):
            self.items.clear()
            entries = [(active, "Running", None)] if active is not None else []
            entries.extend((job, "Pending", index) for index, job in enumerate(pending))
            for job, status, pending_index in entries:
                folder = str(job.settings.data_dir or "")
                item = QTreeWidgetItem([job.label, status, folder])
                item.setToolTip(2, folder)
                item.setData(0, Qt.ItemDataRole.UserRole, pending_index)
                self.items.addTopLevelItem(item)
                if pending_index is not None and pending_index == selected:
                    self.items.setCurrentItem(item)
            for failure in reversed(interrupted):
                path = failure.mrd_path
                item = QTreeWidgetItem([failure.job.label, failure.status, path.name if path is not None else "No MRD"])
                summary = error_summary(failure.detail)
                if len(summary) > 160:
                    summary = summary[:159].rstrip() + "…"
                item.setToolTip(0, summary)
                item.setToolTip(1, summary)
                item.setData(0, _DETAIL_ROLE, failure.detail)
                if path is not None:
                    item.setToolTip(2, path.name)
                    item.setData(2, _MRD_ROLE, str(path))
                self.items.addTopLevelItem(item)
        if hold == "calibration":
            self.message.setText("Calibration review pending")
            self.continue_button.setText("Continue without saving")
        elif hold == "interrupted":
            self.message.setText("Queue paused after an interrupted run")
            self.continue_button.setText("Resume queue")
        else:
            self.message.setText("")
        self.continue_button.setVisible(bool(hold))
        self.continue_button.setEnabled(bool(pending) and board_ready)
        self.clear_button.setEnabled(bool(interrupted))
        self._update_actions()

    def _selected_index(self):
        selected = self.items.selectedItems()
        return selected[0].data(0, Qt.ItemDataRole.UserRole) if selected else None

    def _selected_details(self):
        selected = self.items.selectedItems()
        return selected[0].data(0, _DETAIL_ROLE) if selected else None

    def _update_actions(self):
        self.remove_button.setEnabled(self._selected_index() is not None)
        self.details_button.setVisible(bool(self._selected_details()))

    def _show_selected_details(self):
        if message := self._selected_details():
            show_error_details(self.window(), message)

    def _remove_selected(self):
        index = self._selected_index()
        if index is not None:
            self.remove_requested.emit(index)

    def _open_mrd(self, item, _column):
        path = item.data(2, _MRD_ROLE)
        if path:
            self.open_requested.emit(Path(path))
