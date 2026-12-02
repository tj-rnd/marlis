"""Browse and review MRD acquisitions without using the acquisition controller."""

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
import re
from threading import Event
from time import monotonic

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from mrd_io import inspect_mrd
from scanner.system_settings import ScannerSettings, load_scanner_settings

from .history_replay import load_history
from .profile_view import format_calibration_review, show_scanner_parameters
from .profile_writeback import save_calibration
from .result_navigation import ResultNavigation
from .result_plots import ResultPlots
from .workflows import VolumeView


_STAMP = re.compile(r"_(\d{8}_\d{6})(?:_\d+)?\.mrd$", re.IGNORECASE)
_STATES = {
    "completed": "Complete",
    "failed": "Interrupted",
    "unclosed": "Incomplete",
    "running": "In progress",
    "unreadable": "Unreadable",
}
_CALIBRATION_KEYS = {"larmor_hz", "rf_full_scale_hz", "gradient_full_scale_t_per_m", "shims_mt_per_m"}
_FILE_THREADS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="qa-mrd")


def serialize_calibration(result):
    """Return the complete proposals without applying them to a scanner profile."""
    if result.calibration_choices is not None:
        options = [(label, (field,)) for label, field in result.calibration_choices.options]
    else:
        options = [("Calibration proposal", result.calibration)] if result.calibration else []
    return [
        {"label": label, "fields": [
            {"key": field.key, "label": field.label, "unit": field.unit,
             "value": list(field.value) if isinstance(field.value, tuple) else field.value}
            for field in fields
        ]}
        for label, fields in options
    ]


def _file_result(task):
    try:
        return task.result(), ""
    except Exception as error:
        return None, str(error) or type(error).__name__


def _acquired_at(path: Path, modified: float) -> datetime:
    match = _STAMP.search(path.name)
    if match is not None:
        try:
            return datetime.strptime(match[1], "%Y%m%d_%H%M%S")
        except ValueError:
            pass
    return datetime.fromtimestamp(modified)


def _inspect_folder(folder, previous, stopped):
    entries = {}
    if folder is None or not folder.exists():
        return entries
    for path in folder.iterdir():
        if stopped.is_set():
            break
        if path.suffix.lower() != ".mrd":
            continue
        try:
            stat = path.stat()
            if not path.is_file():
                continue
        except OSError:
            continue
        revision = (stat.st_size, stat.st_mtime_ns)
        entry = previous.get(path)
        if entry is not None and entry[0] == revision:
            entries[path] = entry
            continue
        try:
            sequence, status = inspect_mrd(path)
        except Exception:
            sequence, status = "", "unreadable"
        entries[path] = (revision, _acquired_at(path, stat.st_mtime), sequence or "", status)
    return entries


class AcquisitionHistory(QWidget):
    """List MRDs in the selected folder and open them in a modeless viewer."""

    def __init__(self, *, profile: Path, can_save, parent=None):
        super().__init__(parent)
        self._folder = None
        self._scan_future = None
        self._scan_stopped = Event()
        self._next_scan = 0.0
        self._cache = {}
        self._rows = ()
        self._running = None
        self._viewer = None
        self._snraware_comparisons = {}
        self._snraware_status = {}
        self._profile = profile
        self._can_save = can_save
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("MRD", "Sequence", "Acquired", "Status"))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemActivated.connect(self._open_item)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addWidget(self.status)
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)

    def set_folder(self, folder: Path | None):
        self._scan_stopped.set()
        self._folder = folder
        self._cache = {}
        self._display_entries()
        self._refresh()

    def set_running(self, path: Path | None):
        old = self._running
        self._running = path
        self._display_entries()
        self._refresh()
        self.refresh_save_state()
        if self._viewer is not None and self._viewer.isVisible():
            self._viewer.set_running(path)
            if path is None and self._viewer.path == old:
                self._viewer.refresh()

    def refresh_save_state(self):
        if self._viewer is not None:
            self._viewer.update_save()

    def set_snraware_status(self, path, message):
        self._snraware_status[path] = message
        if self._viewer is not None and self._viewer.path == path:
            self._viewer.set_snraware_status(message)

    def add_snraware_comparison(self, path, key, comparison):
        comparisons = self._snraware_comparisons.setdefault(path, {})
        comparisons[key] = comparison
        if self._viewer is not None and self._viewer.path == path:
            self._viewer.set_snraware_comparisons(comparisons)
        return comparisons

    def shutdown(self):
        self._timer.stop()
        self._scan_stopped.set()
        if self._scan_future is not None:
            if not self._scan_future.cancel():
                wait((self._scan_future,), timeout=.5)
            self._scan_future = None
        if self._viewer is not None:
            self._viewer.close()

    def _refresh(self):
        if self._scan_future is not None or self._folder is None or not self.isVisible():
            return
        folder, cache = self._folder, self._cache
        self._next_scan = monotonic() + 1.5
        stopped = self._scan_stopped = Event()
        self._scan_future = _FILE_THREADS.submit(lambda: (folder, _inspect_folder(folder, cache, stopped)))

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()
        self._refresh()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    @Slot()
    def _tick(self):
        if self._scan_future is not None and self._scan_future.done():
            task, self._scan_future = self._scan_future, None
            if self._scan_stopped.is_set():
                self._refresh()
            else:
                self._finish_scan(*_file_result(task))
        if monotonic() >= self._next_scan:
            self._refresh()

    def _finish_scan(self, result, error):
        if error:
            self.status.setText(f"Could not read acquisitions: {error}")
        elif result[0] == self._folder:
            self._cache = result[1]
            self._display_entries()
        else:
            self._refresh()

    def _display_entries(self):
        entries = self._cache
        if self._running is not None and self._running.parent == self._folder and self._running not in entries:
            entries = {**entries, self._running: ((), _acquired_at(self._running, datetime.now().timestamp()),
                                                 "", "running")}
        rows = tuple(sorted(
            ((path, date, sequence, "running" if path == self._running else status)
             for path, (_, date, sequence, status) in entries.items()),
            key=lambda row: (row[1], row[0].name), reverse=True,
        ))
        self.status.setText("" if rows else "No MRD acquisitions in this folder.")
        if rows == self._rows:
            return
        selected = self._selected_path()
        self._rows = rows
        self.table.setRowCount(len(rows))
        self.table.clearSelection()
        for row, (path, date, sequence, status) in enumerate(rows):
            for column, value in enumerate((path.name, sequence, date.strftime("%Y-%m-%d %H:%M:%S"),
                                            _STATES.get(status, status))):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                self.table.setItem(row, column, item)
            if path == selected:
                self.table.selectRow(row)

    def _selected_path(self):
        items = self.table.selectedItems()
        return Path(items[0].data(Qt.ItemDataRole.UserRole)) if items else None

    @Slot(QTableWidgetItem)
    def _open_item(self, item):
        self.open(Path(item.data(Qt.ItemDataRole.UserRole)))

    def open(self, path: Path):
        if self._viewer is None:
            self._viewer = _HistoryViewer(self._profile, self._can_save, self)
        self._viewer.set_running(self._running)
        self._viewer.open_path(path)
        self._viewer.set_snraware_status(self._snraware_status.get(path, ""))
        self._viewer.set_snraware_comparisons(self._snraware_comparisons.get(path, {}))
        self._viewer.show()
        self._viewer.raise_()
        self._viewer.activateWindow()


class _HistoryViewer(QDialog, ResultPlots):
    def __init__(self, profile, can_save, parent):
        super().__init__(parent)
        self.resize(1050, 720)
        self._profile = profile
        self._can_save = can_save
        self.path = None
        self._running = None
        self._loading = None
        self._read_future = None
        self._refresh_pending = False
        self._result = None
        self._snapshot = None
        self._changes = {}
        self._snraware_comparisons = {}
        self._charts = []
        self._image_colorbar = None
        self.plots = QVBoxLayout()
        self.navigation = ResultNavigation()
        self.navigation.view_changed.connect(self._render)
        self.status = QLabel()
        self.snraware_status = QLabel()
        self.snraware_status.hide()
        self.detail = QLabel()
        self.review = QLabel()
        for label in (self.status, self.detail, self.review, self.snraware_status):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
        self.calibration = QComboBox()
        self.calibration.setAccessibleName("Calibration proposal")
        self.calibration.currentIndexChanged.connect(self._review)
        self.reload_button = QPushButton("Refresh")
        self.reload_button.clicked.connect(self.refresh)
        self.baseline_button = QPushButton("Acquisition calibration")
        self.baseline_button.clicked.connect(self._show_baseline)
        self.save_button = QPushButton("Save to scanner profile")
        self.save_button.clicked.connect(self._save)
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.status, 1)
        toolbar.addWidget(self.baseline_button)
        toolbar.addWidget(self.reload_button)
        actions = QHBoxLayout()
        actions.addWidget(self.calibration)
        actions.addStretch()
        actions.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.navigation)
        layout.addLayout(self.plots, 1)
        layout.addWidget(self.detail)
        layout.addWidget(self.snraware_status)
        layout.addWidget(self.review)
        layout.addLayout(actions)
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._check_read)
        self.finished.connect(self._release)
        self._reset_result()

    def set_running(self, path):
        self._running = path
        self._show_status()

    def set_snraware_status(self, message):
        self.snraware_status.setText(message)
        self.snraware_status.setVisible(bool(message))

    def set_snraware_comparisons(self, comparisons):
        self._snraware_comparisons = comparisons
        self._show_snraware()

    def _show_snraware(self):
        if self._result is not None:
            self.navigation.show_snraware(self._result.snraware | self._snraware_comparisons)

    def open_path(self, path):
        if self.path != path:
            self.path = path
            self.setWindowTitle(path.name)
            self._reset_result()
        self.refresh()

    @Slot()
    def refresh(self):
        if self.path is None:
            return
        if self._loading is not None:
            self._refresh_pending = True
            return
        path = self.path
        self._loading = path
        self.reload_button.setEnabled(False)
        self.status.setText("Reading MRD…")
        self.update_save()
        self._read_future = _FILE_THREADS.submit(load_history, path)

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    @Slot()
    def _check_read(self):
        if self._read_future is not None and self._read_future.done():
            task, self._read_future = self._read_future, None
            self._finish_load(*_file_result(task))

    def _finish_load(self, result, error):
        loaded, self._loading = self._loading, None
        self.reload_button.setEnabled(True)
        if loaded == self.path:
            if error:
                self.status.setText(f"Could not read MRD: {error}")
                self._result = None
                self._snapshot = None
                self._changes = {}
                self.calibration.hide()
                self.baseline_button.hide()
                self.save_button.hide()
                self.update_save()
            else:
                self._display(result)
        if self.path is not None and self._refresh_pending:
            self._refresh_pending = False
            self.refresh()

    def _reset_result(self):
        self._result = None
        self._snapshot = None
        self._changes = {}
        self.navigation.clear()
        self._reset_charts()
        self.detail.clear()
        self.review.clear()
        self.calibration.clear()
        self.calibration.hide()
        self.baseline_button.hide()
        self.save_button.hide()

    @Slot()
    def _release(self):
        self.path = None
        self._refresh_pending = False
        self._snraware_comparisons = {}
        self.set_snraware_status("")
        self._reset_result()

    def _show_status(self):
        if self._result is None or self._loading is not None:
            return
        status = "running" if self.path == self._running else self._result.status
        self.status.setText(f"{self._result.sequence_name} · {_STATES.get(status, status)}")

    def _display(self, result):
        mode = self.navigation.mode.currentText()
        group_item = self.navigation.group_item.currentText()
        component = self.navigation.component.currentText()
        plane = self.navigation.plane.currentText()
        legend = self.navigation.legend.isChecked()
        slice_index = self.navigation.index.value()
        self._reset_result()
        self._result = result
        self._show_status()
        with QSignalBlocker(self.navigation):
            for label, view in result.acquisitions:
                self.navigation.add_acquisition(label, view)
            for group, label, view in result.volumes:
                if group is None:
                    self.navigation.add_series_volume(label, view)
                else:
                    self.navigation.add_group_volume(group, label, view)
            if result.summaries:
                self.navigation.show_summaries(result.summaries, initial_summary=result.initial_summary)
            if result.window_series is not None:
                self.navigation.show_window_series(result.window_series)
            elif not (result.acquisitions or result.volumes or result.summaries) and result.view is not None:
                if isinstance(result.view, VolumeView):
                    self.navigation.show_volume(result.view)
                else:
                    self._render(result.view)
            if mode and self.navigation.mode.findText(mode) >= 0:
                self.navigation.mode.setCurrentText(mode)
                if not self.navigation.group_item.isHidden():
                    self.navigation.group_item.setCurrentText(group_item)
                self.navigation.component.setCurrentText(component)
                self.navigation.plane.setCurrentText(plane)
                self.navigation.legend.setChecked(legend)
                self.navigation.index.setValue(slice_index)
            self._show_snraware()
        self.navigation.show_selected()
        if not self._charts:
            self.detail.setText(result.detail or "No complete preview is available yet.")
        self.baseline_button.setVisible(bool(result.scanner_profile))
        if result.status == "completed" and result.calibration_options:
            self.calibration.addItem("Select a proposal…")
            self.calibration.addItems([label for label, _fields in result.calibration_options])
            self.calibration.show()
            self.save_button.show()
        self.update_save()

    @Slot(object)
    def _render(self, view):
        if view.figure is not None:
            self._render_figure(view.figure)
        elif view.denoised_image is not None:
            self._render_comparison(view.image, view.denoised_image, view.snraware_qc,
                                    q_corrected=view.q_corrected_image)
        elif view.image is not None:
            self._render_image(view.image)
        else:
            self._render_curves(view.curves)
        detail = "\n".join(text for text in (view.detail, self._result.detail if self._result else "") if text)
        self.detail.setText(detail)

    @Slot()
    def _review(self):
        self._snapshot = None
        self._changes = {}
        self.review.clear()
        index = self.calibration.currentIndex() - 1
        if self._result is not None and self._result.status == "completed" and index >= 0:
            _, fields = self._result.calibration_options[index]
            try:
                snapshot = self._profile.read_bytes()
                current = load_scanner_settings(self._profile)
                if self._profile.read_bytes() != snapshot:
                    raise ValueError("The scanner profile changed while loading. Select the proposal again.")
                if any(field.key not in _CALIBRATION_KEYS for field in fields):
                    raise ValueError("This proposal contains an unsupported calibration field.")
            except (OSError, ValueError) as error:
                self.review.setText(str(error))
            else:
                self._snapshot = snapshot
                self._changes = {field.key: field.value for field in fields}
                self.review.setText("\n".join(
                    format_calibration_review(field.key, getattr(current, field.key),
                                              proposed=field.value, value_label="Current")
                    for field in fields
                ))
        self.update_save()

    def update_save(self):
        idle = self._can_save()
        self.save_button.setEnabled(bool(self._changes) and self._loading is None and idle)
        self.save_button.setToolTip("" if idle else "Wait for the current acquisition to finish.")

    @Slot()
    def _save(self):
        if not self._changes or not self._can_save() or self._loading is not None:
            return
        try:
            save_calibration(self._profile, expected=self._snapshot, changes=self._changes)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Scanner profile", str(error))
            self._review()
        else:
            self.calibration.setCurrentIndex(0)
            self.review.setText("Calibration saved to scanner profile.")

    @Slot()
    def _show_baseline(self):
        if self._result is not None and self._result.scanner_profile:
            scanner = ScannerSettings(**self._result.scanner_profile)
            show_scanner_parameters(self, scanner, title="Acquisition calibration")
