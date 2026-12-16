"""Browse and review MRD acquisitions without using the acquisition controller."""

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from math import floor
from pathlib import Path
import re
from threading import Event
from time import monotonic

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from mrd_io import inspect_mrd
from scanner.system_settings import ScannerSettings, load_scanner_settings

from .acquisition_parameters import show_acquisition_parameters
from .history_replay import load_history, save_history_map
from .mrd_notices import mrd_notice
from .profile_view import format_calibration_review, show_scanner_parameters
from .profile_writeback import save_calibration
from .relaxometry_voxel import AdcVoxelSeries, RelaxometryVoxelDialog, VoxelFitSeries
from .result_navigation import DEFAULT_FIELD_PADDING, ResultNavigation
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
        self._threshold_original = None
        self._threshold_future = None
        self._threshold_preview = None
        self._map_save = None
        self._map_saved_notice = None
        self._snapshot = None
        self._changes = {}
        self._snraware_comparisons = {}
        self._charts = []
        self._image_colorbar = None
        self._voxel_dialog = None
        self._voxel_series: dict[str, VoxelFitSeries | AdcVoxelSeries] = {}
        self.plots = QVBoxLayout()
        self.navigation = ResultNavigation()
        self.navigation.view_changed.connect(self._render)
        self.status = QLabel()
        self.snraware_status = QLabel()
        self.snraware_status.hide()
        self.detail = QLabel()
        self.voxel_hint = QLabel()
        self.review = QLabel()
        self.threshold_status = QLabel()
        for label in (self.status, self.detail, self.voxel_hint, self.review, self.snraware_status,
                      self.threshold_status):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
        self.calibration = QComboBox()
        self.calibration.setAccessibleName("Calibration proposal")
        self.calibration.currentIndexChanged.connect(self._review)
        self.reload_button = QPushButton("Refresh")
        self.reload_button.clicked.connect(self.refresh)
        self.threshold_input = QDoubleSpinBox()
        self.threshold_input.setDecimals(2)
        self.threshold_input.setSingleStep(.5)
        self.threshold_input.setMinimumWidth(84)
        self.threshold_input.valueChanged.connect(self._update_threshold_controls)
        self.threshold_label = QLabel()
        self.threshold_label.setTextFormat(Qt.TextFormat.PlainText)
        self.threshold_label.setBuddy(self.threshold_input)
        self.recalculate_button = QPushButton("Recalculate map")
        self.recalculate_button.clicked.connect(self._recalculate_map)
        self.reset_threshold_button = QPushButton("Reset")
        self.reset_threshold_button.setAccessibleName("Reset map threshold")
        self.reset_threshold_button.clicked.connect(self._reset_threshold)
        self.threshold_controls = QWidget()
        threshold_row = QHBoxLayout(self.threshold_controls)
        threshold_row.setContentsMargins(0, 0, 0, 0)
        threshold_row.addWidget(self.threshold_label)
        threshold_row.addWidget(self.threshold_input)
        threshold_row.addWidget(self.recalculate_button)
        threshold_row.addWidget(self.reset_threshold_button)
        self.save_map_button = QPushButton("Save map version")
        self.save_map_button.setToolTip("Add this map to the MRD and retain all previous versions.")
        self.save_map_button.clicked.connect(self._save_map_version)
        threshold_row.addWidget(self.save_map_button)
        threshold_row.addWidget(self.threshold_status, 1)
        self.threshold_controls.hide()
        self.version_picker = QComboBox()
        self.version_picker.setAccessibleName("Map version")
        self.version_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.version_picker.currentIndexChanged.connect(self._select_map_version)
        self.version_controls = QWidget()
        version_row = QHBoxLayout(self.version_controls)
        version_row.setContentsMargins(0, 0, 0, 0)
        version_label = QLabel("Map version")
        version_label.setBuddy(self.version_picker)
        version_row.addWidget(version_label)
        version_row.addWidget(self.version_picker)
        self.version_controls.hide()
        self.parameters_button = QPushButton("Acquisition parameters")
        self.parameters_button.clicked.connect(self._show_parameters)
        self.baseline_button = QPushButton("Acquisition calibration")
        self.baseline_button.clicked.connect(self._show_baseline)
        self.save_button = QPushButton("Save to scanner profile")
        self.save_button.clicked.connect(self._save)
        toolbar = QHBoxLayout()
        toolbar.addWidget(self.status, 1)
        toolbar.addWidget(self.version_controls)
        toolbar.addWidget(self.parameters_button)
        toolbar.addWidget(self.baseline_button)
        toolbar.addWidget(self.reload_button)
        actions = QHBoxLayout()
        actions.addWidget(self.calibration)
        actions.addStretch()
        actions.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.threshold_controls)
        layout.addWidget(self.navigation)
        layout.addWidget(self.voxel_hint)
        layout.addLayout(self.plots, 1)
        layout.addWidget(self.detail)
        layout.addWidget(self.snraware_status)
        layout.addWidget(self.review)
        layout.addLayout(actions)
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._check_read)
        self.finished.connect(self._release)
        self._forget_threshold()
        self._reset_result()

    def set_running(self, path):
        self._running = path
        self._show_status()
        self._update_threshold_controls()

    def set_snraware_status(self, message):
        self.snraware_status.setText(message)
        self.snraware_status.setVisible(bool(message))

    def set_snraware_comparisons(self, comparisons):
        self._snraware_comparisons = comparisons
        self._show_snraware()

    def _show_snraware(self):
        self._voxel_series.clear()
        if self._result is not None:
            self.navigation.show_snraware(self._active_snraware())

    def _active_snraware(self):
        comparisons = self._snraware_comparisons
        if self._threshold_preview is not None or self._result.map_version:
            comparisons = {key: value for key, value in comparisons.items() if isinstance(key, int)}
        return self._result.snraware | comparisons

    def open_path(self, path):
        if self.path != path:
            self.path = path
            self.setWindowTitle(path.name)
            self._forget_threshold()
            self._reset_result()
        self.refresh()

    @Slot()
    def refresh(self):
        self._load_map()

    @Slot(int)
    def _select_map_version(self, index):
        if index >= 0 and self.version_picker.isEnabled():
            self._load_map(index)

    def _load_map(self, version=None):
        if self.path is None:
            return
        if self._loading is not None or (self._map_save is not None and self._map_save[0] == self.path):
            self._refresh_pending = True
            return
        path = self.path
        self._cancel_threshold_task()
        self.threshold_status.clear()
        self._loading = path
        self.reload_button.setEnabled(False)
        self._update_threshold_controls()
        self.status.setText("Reading MRD…")
        self.update_save()
        options = {} if version is None else {"map_version": version}
        self._read_future = _FILE_THREADS.submit(load_history, path, **options)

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
        if self._threshold_future is not None and self._threshold_future[0].done():
            (task, value), self._threshold_future = self._threshold_future, None
            self._finish_recalculation(value, *_file_result(task))
        if self._map_save is not None and self._map_save[1].done():
            (path, task), self._map_save = self._map_save, None
            self._finish_map_save(path, _file_result(task)[1])

    def _finish_load(self, result, error):
        loaded, self._loading = self._loading, None
        self.reload_button.setEnabled(True)
        if loaded == self.path:
            if error:
                self.status.setText(f"Could not read MRD: {mrd_notice(error, loaded)}")
                if self._threshold_original is not None:
                    with QSignalBlocker(self.version_picker):
                        self.version_picker.setCurrentIndex(self._threshold_original.map_version)
                self._update_threshold_controls()
                self.update_save()
            else:
                self._forget_threshold()
                self._display(result)
                self._set_original_threshold(result)
                if self._map_saved_notice == loaded:
                    self.threshold_status.setText("Map version saved.")
            if self._map_saved_notice == loaded:
                self._map_saved_notice = None
        if self.path is not None and self._refresh_pending:
            self._refresh_pending = False
            self.refresh()

    def _set_original_threshold(self, result):
        spec = result.map_threshold
        versions = result.map_versions or (("Original",) if spec is not None else ())
        with QSignalBlocker(self.version_picker):
            self.version_picker.clear()
            self.version_picker.addItems(versions)
            self.version_picker.setCurrentIndex(result.map_version)
        self.version_controls.setVisible(bool(versions))
        if spec is not None:
            self._threshold_original = result
            self.threshold_label.setText(spec.label)
            self.threshold_input.setAccessibleName(spec.label)
            with QSignalBlocker(self.threshold_input):
                self.threshold_input.setRange(0, max(spec.maximum, spec.original))
                self.threshold_input.setValue(spec.original)
            self.threshold_controls.show()
        self._update_threshold_controls()

    def _cancel_threshold_task(self):
        if self._threshold_future is not None:
            task, _ = self._threshold_future
            task.cancel()
            self._threshold_future = None

    def _forget_threshold(self):
        self._cancel_threshold_task()
        self._threshold_original = None
        self._threshold_preview = None
        self.threshold_status.clear()
        self.threshold_controls.hide()
        self.version_controls.hide()
        self._update_threshold_controls()

    def _update_threshold_controls(self):
        original = self._threshold_original
        available = self._loading is None and self._threshold_future is None and self._map_save is None
        enabled = original is not None and available
        self.version_picker.setEnabled(available and self.version_picker.count() > 1)
        self.save_map_button.setEnabled(
            enabled and self.path is not None and self.path != self._running and self._result is not None
            and self._result.status == "completed" and self._result.measurement_id is not None
            and self._threshold_preview is not None and self.threshold_input.value() == self._threshold_preview
        )
        self.threshold_input.setEnabled(enabled)
        self.recalculate_button.setEnabled(enabled)
        can_reset = False
        if enabled:
            initial = round(original.map_threshold.original, self.threshold_input.decimals())
            can_reset = self._threshold_preview is not None or self.threshold_input.value() != initial
        self.reset_threshold_button.setEnabled(can_reset)

    @Slot()
    def _recalculate_map(self):
        if not self.recalculate_button.isEnabled():
            return
        spec = self._threshold_original.map_threshold
        value = self.threshold_input.value()
        if value == round(spec.original, self.threshold_input.decimals()):
            self._restore_original_threshold()
            return
        self._threshold_future = (_FILE_THREADS.submit(spec.recalculate, value), value)
        self.threshold_status.setText("Recalculating map…")
        self._update_threshold_controls()

    def _finish_recalculation(self, value, result, error):
        if error:
            self.threshold_status.setText(f"Could not recalculate map: {mrd_notice(error, self.path)}")
        else:
            self._threshold_preview = value
            self._display(result)
            self.threshold_status.setText(f"Temporary preview · {value:g}")
        self._update_threshold_controls()

    @Slot()
    def _save_map_version(self):
        if not self.save_map_button.isEnabled():
            return
        path = self.path
        task = _FILE_THREADS.submit(save_history_map, path, self._result, self._threshold_preview)
        self._map_save = path, task
        self.reload_button.setEnabled(False)
        self.threshold_status.setText("Saving map version…")
        self._update_threshold_controls()

    def _finish_map_save(self, path, error):
        self.reload_button.setEnabled(self._loading is None)
        if path == self.path:
            if error:
                self.threshold_status.setText(f"Could not save map version: {mrd_notice(error, path)}")
            else:
                self._map_saved_notice = path
                self._refresh_pending = False
                self.refresh()
        self._update_threshold_controls()

    @Slot()
    def _reset_threshold(self):
        if self.reset_threshold_button.isEnabled():
            self._restore_original_threshold()

    def _restore_original_threshold(self):
        original = self._threshold_original
        had_preview = self._threshold_preview is not None
        self._threshold_preview = None
        self.threshold_status.clear()
        self.threshold_input.setValue(original.map_threshold.original)
        if had_preview:
            self._display(original)
        self._update_threshold_controls()

    def _reset_result(self, *, padding_factor=DEFAULT_FIELD_PADDING, preserve_relaxometry_color_scale=False):
        self._result = None
        self._snapshot = None
        self._changes = {}
        self.navigation.clear(padding_factor=padding_factor,
                              preserve_relaxometry_color_scale=preserve_relaxometry_color_scale)
        self._reset_charts()
        self.detail.clear()
        self.voxel_hint.hide()
        self._voxel_series.clear()
        if self._voxel_dialog is not None:
            self._voxel_dialog.hide()
        self.review.clear()
        self.calibration.clear()
        self.calibration.hide()
        self.parameters_button.hide()
        self.baseline_button.hide()
        self.save_button.hide()

    @Slot()
    def _release(self):
        self.path = None
        self._map_saved_notice = None
        self._refresh_pending = False
        self._snraware_comparisons = {}
        self._forget_threshold()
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
        slice_count = self.navigation.index.maximum()
        interpolation_factor = self.navigation.interpolation_factor.value()
        padding_factor = self.navigation.padding_factor.value()
        self._reset_result(padding_factor=padding_factor, preserve_relaxometry_color_scale=True)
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
                self.navigation.interpolation_factor.setValue(interpolation_factor)
                if not self.navigation.padding_factor.isHidden() and slice_count > 1:
                    span = self.navigation.index.maximum() - 1
                    slice_index = round((slice_index - 1) * span / (slice_count - 1)) + 1
                self.navigation.index.setValue(slice_index)
            self._show_snraware()
        self.navigation.show_selected()
        if not self._charts:
            self.detail.setText(mrd_notice(result.detail, self.path) or "No complete preview is available yet.")
        self.parameters_button.setVisible(result.acquisition_parameters is not None)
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
        self._configure_voxel_inspector()
        detail = "\n".join(text for text in (view.detail, self._result.detail if self._result else "") if text)
        self.detail.setText(mrd_notice(detail, self.path))

    def _selected_inspectable_map(self):
        result = self._result
        selected = self.navigation.mode.currentIndex()
        if result is None or result.map_threshold is None or not 0 <= selected < len(result.volumes):
            return None
        _, _, volume = result.volumes[selected]
        if result.relaxometry is not None and volume.comparison_key == result.sequence_name:
            return volume
        if result.adc_source is not None and volume.adc_map and volume.comparison_key == "adc":
            return volume
        return None

    def _configure_voxel_inspector(self):
        if self._selected_inspectable_map() is None:
            self.voxel_hint.hide()
            if self._voxel_dialog is not None:
                self._voxel_dialog.hide()
            return
        self.voxel_hint.setText("Click a map voxel to inspect its signal and fit.")
        self.voxel_hint.show()
        for chart, item, _ in self._charts:
            if not chart.property("mapVoxelPicker"):
                chart.scene().sigMouseClicked.connect(
                    lambda event, chart=chart, item=item: self._inspect_map_voxel(chart, item, event)
                )
                chart.setProperty("mapVoxelPicker", True)

    def _voxel_stage(self, volume, panel, raw_images):
        comparisons = self._active_snraware()
        comparison = comparisons.get(volume.comparison_key)
        if panel == 0:
            map_values = comparison.raw if comparison is not None and comparison.raw is not None else volume.image
            return "Raw", raw_images, map_values

        # Inspect the source series from the snapshot that supplied the displayed map.
        archived = self._result.snraware
        source_stages = archived if comparison is archived.get(volume.comparison_key) else self._snraware_comparisons
        if panel == 1 and comparison.q_corrected is not None:
            stage, attribute = "Q-corrected", "q_corrected"
        else:
            stage, attribute = "SNRAware", "image"
        map_values = getattr(comparison, attribute)
        images = tuple(getattr(source_stages.get(index), attribute, None) for index in range(len(raw_images)))
        return stage, images, map_values

    def _inspect_map_voxel(self, chart, item, event):
        volume = self._selected_inspectable_map()
        if volume is None or self._loading is not None or event.button() != Qt.MouseButton.LeftButton:
            return
        panel = next((index for index, (plot, _, _) in enumerate(self._charts) if chart is plot), None)
        scene_point = event.scenePos()
        if panel is None or not chart.getViewBox().sceneBoundingRect().contains(scene_point):
            return
        point = item.mapFromScene(scene_point)
        row, column = floor(point.y()), floor(point.x())
        plane = self.navigation.index.value() - 1
        if not (0 <= plane < volume.image.shape[0] and 0 <= row < volume.image.shape[1]
                and 0 <= column < volume.image.shape[2]):
            return

        result = self._result
        source = result.adc_source if volume.adc_map else result.relaxometry
        stage, images, map_values = self._voxel_stage(volume, panel, source.images)
        if any(image is None or image.shape != map_values.shape for image in images):
            if self._voxel_dialog is not None:
                self._voxel_dialog.hide()
            self.voxel_hint.setText(f"The complete {stage} source series is unavailable for inspection.")
            return
        index = (plane, row, column)
        position = " · ".join(f"{axis.upper()} {value}" for axis, value in zip(volume.axes[::-1], index, strict=True))
        series = self._voxel_series.get(stage)
        try:
            if series is None:
                if volume.adc_map:
                    series = AdcVoxelSeries(source.b_values, images)
                else:
                    threshold = result.preview_threshold
                    if threshold is None:
                        threshold = result.map_threshold.original
                    series = VoxelFitSeries(result.sequence_name, source.times_s, images, threshold, source.noise_sigma_mv)
                self._voxel_series[stage] = series
            inspection = series.inspect(index, map_values[index])
        except ValueError as error:
            if self._voxel_dialog is not None:
                self._voxel_dialog.hide()
            self.voxel_hint.setText(f"Voxel inspection is unavailable: {error}")
            return
        if self._voxel_dialog is None:
            self._voxel_dialog = RelaxometryVoxelDialog(self)
        self.voxel_hint.setText("Click a map voxel to inspect its signal and fit.")
        if volume.adc_map:
            self._voxel_dialog.show_adc(inspection, position=position, stage=stage)
        else:
            self._voxel_dialog.show_voxel(inspection, position=position, stage=stage)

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
    def _show_parameters(self):
        if self._result is not None and self._result.acquisition_parameters is not None:
            show_acquisition_parameters(self, self._result.acquisition_parameters)

    @Slot()
    def _show_baseline(self):
        if self._result is not None and self._result.scanner_profile:
            scanner = ScannerSettings(**self._result.scanner_profile)
            show_scanner_parameters(self, scanner, title="Acquisition calibration")
