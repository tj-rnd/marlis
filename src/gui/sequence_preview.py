"""Display the requested Pulseq waveforms for one selected repetition."""

from __future__ import annotations

from datetime import datetime
from functools import partial
from itertools import count
from math import isclose
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSignalBlocker, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pypulseq import Sequence

    from .preview_plan import SelectionItems, SequencePreviewPlan


_TRACES = (
    ("RF", "RF amplitude", "Hz", "#8b4d25", Qt.PenStyle.SolidLine),
    ("Gx", "Gx", "mT/m", "#245b7d", Qt.PenStyle.SolidLine),
    ("Gy", "Gy", "mT/m", "#236e59", Qt.PenStyle.DashLine),
    ("Gz", "Gz", "mT/m", "#654985", Qt.PenStyle.DashDotLine),
    ("ADC", "ADC", "", "#326586", Qt.PenStyle.DotLine),
)
_PREVIEW_ERRORS = (OSError, ValueError, TypeError, IndexError, RuntimeError, Warning, ArithmeticError, MemoryError)


class _PulseqExportWorker(QThread):
    """Build and write a complete Pulseq program outside the GUI event loop."""

    writing = Signal()

    def __init__(self, build_full: Callable[[], Sequence], path: Path, overwrite: bool, parent=None):
        super().__init__(parent)
        self._build_full = build_full
        self.path = path
        self._overwrite = overwrite
        self.error: str | None = None

    def run(self) -> None:
        try:
            sequence = self._build_full()
            self.writing.emit()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".pulseq-export-", dir=self.path.parent) as directory:
                staged = Path(directory) / self.path.name
                sequence.write(str(staged), remove_duplicates=False)
                if self._overwrite:
                    staged.replace(self.path)
                else:
                    try:
                        # Publish atomically and fail if the destination now exists.
                        if os.name == "nt":
                            staged.rename(self.path)
                        else:
                            self.path.hardlink_to(staged)
                    except FileExistsError as error:
                        raise FileExistsError(
                            "A file was created at the selected destination. Choose a new name."
                        ) from error
        except Exception as error:
            self.error = str(error) or type(error).__name__


def _waveform_plot(plot, label: str, unit: str = ""):
    plot.showGrid(x=True, y=True, alpha=0.13)
    plot.setLabel("left", label, units=unit, color="#364d62")
    plot.getAxis("left").setWidth(82)
    for axis in ("left", "bottom"):
        plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.getAxis(axis).setTextPen("#364d62")
    plot.setMouseEnabled(x=True, y=False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    region = pg.LinearRegionItem(
        (0, 0), movable=False, brush=pg.mkBrush(76, 131, 171, 30),
        pen=pg.mkPen(None),
    )
    region.setZValue(-2)
    region.hide()
    plot.addItem(region, ignoreBounds=True)
    return region


def _full_scale_line(plot, label: str | None = None):
    line = pg.InfiniteLine(
        angle=0, movable=False, pen=pg.mkPen("#657788", style=Qt.PenStyle.DashLine),
        label=label, labelOpts={"position": 0.96, "color": "#364d62", "anchors": [(1, 0), (1, 1)]},
    )
    line.setZValue(-1)
    line.hide()
    plot.addItem(line, ignoreBounds=True)
    return line


def _adc_and_preparation(sequence: Sequence, duration_ms: float):
    adc_times = [0.0]
    adc_values = [0]
    preparation = None
    preparation_s = sequence.definitions.get("PreparationTE")
    elapsed = 0.0
    for block_id, block_duration in sequence.block_durations.items():
        block = sequence.get_block(block_id)
        if block.adc is not None:
            start = (elapsed + block.adc.delay) * 1e3
            end = start + block.adc.dwell * block.adc.num_samples * 1e3
            adc_times.extend((start, start, end, end))
            adc_values.extend((0, 1, 1, 0))
        if preparation_s is not None and block.rf is not None and block.rf.use == "excitation":
            start = elapsed + block_duration
            preparation = (start * 1e3, (start + preparation_s) * 1e3)
        elapsed += block_duration
    adc_times.append(duration_ms)
    adc_values.append(0)
    return np.asarray(adc_times), np.asarray(adc_values), preparation


class _SelectionControl(QWidget):
    changed = Signal()

    def __init__(self, label: str):
        super().__init__()
        self.choice = QComboBox()
        self.choice.setAccessibleName(label)
        self.choice.setToolTip(label)
        self.choice.setMaximumWidth(250)
        self.number = QSpinBox()
        self.number.setAccessibleName(label)
        self.number.setToolTip(label)
        self.number.setKeyboardTracking(False)
        self.label = QLabel(label)
        self.label.setVisible(label not in ("TR type", "TR number"))
        self.choice.currentIndexChanged.connect(self.changed)
        self.number.valueChanged.connect(self.changed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.choice)
        layout.addWidget(self.number)
        self._numbered = False
        self._items = None

    def set_items(self, items: SelectionItems):
        self._numbered = isinstance(items, int)
        self.label.setBuddy(self.number if self._numbered else self.choice)
        self.choice.setVisible(not self._numbered)
        self.number.setVisible(self._numbered)
        if self._numbered:
            if items < 1:
                raise ValueError(f"No {self.label.text().lower()} available.")
            if items != self._items:
                with QSignalBlocker(self.number):
                    self.number.setRange(1, items)
                    self.number.setSuffix(f" / {items}")
                    self.number.setValue(1)
        else:
            if not items:
                raise ValueError(f"No {self.label.text().lower()} available.")
            if items != self._items:
                with QSignalBlocker(self.choice):
                    self.choice.clear()
                    self.choice.addItems(items)
                    self.choice.setEnabled(self.choice.count() > 1)
        self._items = items
        self.show()

    @property
    def index(self):
        return self.number.value() - 1 if self._numbered else self.choice.currentIndex()


class SequencePreviewDialog(QDialog):
    """Build and plot the selected segment of a captured acquisition plan."""

    def __init__(self, sequence_name: str, plan: SequencePreviewPlan, parent=None, *,
                 data_directory: Path | None = None, export_name: str = "sequence",
                 rf_full_scale_hz: float | None = None,
                 gradient_full_scale_t_per_m: tuple[float, float, float] | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"{sequence_name} · Sequence preview")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(940, 610)
        self._plan = plan
        self._rf_full_scale_hz = rf_full_scale_hz
        self._gradient_full_scales_mt_per_m = (
            (None, None, None) if gradient_full_scale_t_per_m is None
            else tuple(scale * 1e3 for scale in gradient_full_scale_t_per_m)
        )
        self._export_name = Path(export_name).name or "sequence"
        self._data_directory = Path(data_directory) if data_directory is not None else None
        self._duration_ms = None
        self._export_worker: _PulseqExportWorker | None = None
        self.selection_controls = [_SelectionControl(selector.label) for selector in plan.selections]
        self.overlay_button = QPushButton("Overlay traces")
        self.overlay_button.setCheckable(True)
        self.overlay_button.setToolTip("Show all traces together, each scaled to its own peak.")
        self.reset_zoom = QPushButton(plan.range_label)
        self.reset_zoom.setToolTip("Restore the full time range.")
        self.preparation_key = QLabel('<span style="color: #a9c2d5">&#9632;</span> Diffusion preparation')
        self.preparation_key.setAccessibleName("Shaded area: diffusion preparation")
        self.preparation_key.hide()
        controls = QHBoxLayout()
        for control in self.selection_controls:
            controls.addWidget(control)
        controls.addStretch()
        plot_controls = controls
        if len(self.selection_controls) > 2:
            plot_controls = QHBoxLayout()
            plot_controls.addStretch()
        plot_controls.addWidget(self.preparation_key)
        plot_controls.addWidget(self.overlay_button)
        plot_controls.addWidget(self.reset_zoom)

        self.chart = pg.GraphicsLayoutWidget()
        self.chart.setBackground("w")
        self.chart.setAccessibleName("RF, gradient and ADC waveforms")
        self._plots = []
        self._curves = []
        self._preparations = []
        for index, (_, label, unit, color, _) in enumerate(_TRACES):
            plot = self.chart.addPlot(row=index, col=0)
            self._preparations.append(_waveform_plot(plot, label, unit))
            self._curves.append(plot.plot(pen=pg.mkPen(color, width=1.4)))
            self._plots.append(plot)

        self._full_scale_lines = [(_full_scale_line(self._plots[0], "100%"),)]
        for plot in self._plots[1:4]:
            upper, lower = _full_scale_line(plot, "100%"), _full_scale_line(plot)
            upper.label.setToolTip("Peak of the selected Pulseq gradient. Shim offsets are applied during acquisition.")
            self._full_scale_lines.append((upper, lower))

        time_axis = self._plots[-1]
        time_axis.setLabel("bottom", "Time", units="ms", color="#364d62")
        time_axis.getAxis("left").setTicks([[(0, "0"), (1, "1")]])
        time_axis.setYRange(-0.1, 1.15, padding=0)
        for plot in self._plots[:-1]:
            plot.setXLink(time_axis)
            plot.getAxis("bottom").setStyle(showValues=False)

        self.overlay_chart = pg.PlotWidget(background="w")
        self.overlay_chart.setAccessibleName("RF, gradient and ADC waveforms overlaid")
        self._overlay_plot = self.overlay_chart.getPlotItem()
        self._overlay_preparation = _waveform_plot(self._overlay_plot, "Amplitude (% of own peak)")
        self._preparations.append(self._overlay_preparation)
        self._overlay_plot.setLabel("bottom", "Time", units="ms", color="#364d62")
        self._overlay_plot.setYRange(-112, 135, padding=0)
        legend = self._overlay_plot.addLegend(
            colCount=len(_TRACES), offset=(-10, 10), brush=pg.mkBrush(255, 255, 255, 235),
            pen=pg.mkPen("#d6dee6"), labelTextColor="#364d62",
        )
        legend.setToolTip("Click a legend sample to hide or show its trace.")
        self._overlay_curves = [
            self._overlay_plot.plot(name=name, pen=pg.mkPen(color, width=1.7, style=style))
            for name, _, _, color, style in _TRACES
        ]
        self._charts = QStackedWidget()
        self._charts.addWidget(self.chart)
        self._charts.addWidget(self.overlay_chart)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.hide()
        self.export_status = QLabel()
        self.export_status.hide()
        self.export_progress = QProgressBar()
        self.export_progress.setRange(0, 0)
        self.export_progress.setTextVisible(False)
        self.export_progress.setAccessibleName("Pulseq export progress")
        self.export_progress.hide()
        self._export_start_timer = QTimer(self)
        self._export_start_timer.setSingleShot(True)
        self._export_start_timer.timeout.connect(self._start_export)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self._close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        self.export_button = buttons.addButton("Export full sequence (.seq)…", QDialogButtonBox.ButtonRole.ActionRole)
        self.export_button.setObjectName("exportFullPulseq")
        self.export_button.setEnabled(plan.build_full is not None)
        if plan.build_full is None:
            self.export_button.setToolTip("This workflow does not provide a single complete Pulseq program in advance.")
        self.export_button.clicked.connect(self._export_full_sequence)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        if plot_controls is not controls:
            layout.addLayout(plot_controls)
        layout.addWidget(self._charts, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.export_status)
        layout.addWidget(self.export_progress)
        layout.addWidget(buttons)

        for index, control in enumerate(self.selection_controls):
            control.changed.connect(partial(self._refresh_selection, index + 1))
        self.overlay_button.toggled.connect(self._change_view)
        self.reset_zoom.clicked.connect(self._show_full_tr)
        self._refresh_selection(0)

    def _export_display_path(self, path: Path) -> str:
        if self._data_directory is not None and path.is_relative_to(self._data_directory):
            return path.relative_to(self._data_directory).as_posix()
        return path.name

    def _choose_export_path(self) -> tuple[Path, bool] | None:
        filename = f"{self._export_name}_{datetime.now():%Y%m%d_%H%M%S}.seq"
        directory = Path.home()
        if self._data_directory is not None:
            base = self._data_directory / "pulseq_files" / filename
            suggested = base
            for suffix in count(2):
                if not (suggested.exists() or suggested.is_symlink()):
                    break
                suggested = base.with_stem(f"{base.stem}_{suffix}")
            filename = suggested.name
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Export full sequence")
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setText("Save the complete Pulseq sequence?")
            dialog.setInformativeText(self._export_display_path(suggested))
            dialog.setStandardButtons(QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel)
            other = dialog.addButton("Choose location", QMessageBox.ButtonRole.ActionRole)
            dialog.setDefaultButton(QMessageBox.StandardButton.Save)
            try:
                result = dialog.exec()
                if result == QMessageBox.StandardButton.Save:
                    return suggested, False
                if dialog.clickedButton() is not other:
                    return None
            finally:
                dialog.deleteLater()
            for parent in (suggested.parent, self._data_directory):
                if parent.is_dir():
                    directory = parent
                    break

        selected, _ = QFileDialog.getSaveFileName(
            self, "Export full sequence", str(directory / filename), "Pulseq files (*.seq)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not selected:
            return None
        path = Path(selected)
        if path.suffix.lower() != ".seq":
            path = path.with_name(path.name + ".seq")
        overwrite = path.exists() or path.is_symlink()
        if overwrite and QMessageBox.question(
            self, "Replace Pulseq file", f"Replace the existing file?\n{self._export_display_path(path)}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return None
        return path, overwrite

    @property
    def export_in_progress(self) -> bool:
        return self._export_worker is not None

    def closeEvent(self, event):
        if self.export_in_progress:
            event.ignore()
        else:
            super().closeEvent(event)

    def reject(self):
        if not self.export_in_progress:
            super().reject()

    def _export_full_sequence(self):
        build_full = self._plan.build_full
        if build_full is None or self.export_in_progress:
            return
        try:
            destination = self._choose_export_path()
        except _PREVIEW_ERRORS as error:
            QMessageBox.warning(self, "Export full sequence", str(error) or type(error).__name__)
            return
        if destination is None:
            return
        path, overwrite = destination

        worker = _PulseqExportWorker(build_full, path, overwrite, self)
        self._export_worker = worker
        self.export_status.setText("Preparing the full Pulseq sequence…")
        worker.writing.connect(self._show_export_writing, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._finish_export, Qt.ConnectionType.QueuedConnection)

        self.export_progress.installEventFilter(self)
        # A hidden or minimized preview may not receive a paint event.
        self._export_start_timer.start(250)
        self._set_export_active(True)

    def eventFilter(self, watched, event):
        if watched is self.export_progress and event.type() == QEvent.Type.Paint:
            # Let the paint finish before the worker begins the full sequence build.
            self.export_progress.removeEventFilter(self)
            self._export_start_timer.start(0)
        return super().eventFilter(watched, event)

    @Slot()
    def _start_export(self):
        self.export_progress.removeEventFilter(self)
        self._export_worker.start()

    def _set_export_active(self, exporting: bool):
        self.export_status.setVisible(exporting)
        self.export_progress.setVisible(exporting)
        self.export_button.setEnabled(not exporting)
        self._close_button.setEnabled(not exporting)
        for control in self.selection_controls:
            control.setEnabled(not exporting)

    @Slot()
    def _show_export_writing(self):
        self.export_status.setText("Saving Pulseq file…")

    @Slot()
    def _finish_export(self):
        worker = self._export_worker
        self._export_worker = None
        self._set_export_active(False)
        if worker.error is not None:
            QMessageBox.warning(self, "Export full sequence", worker.error)
        else:
            self.status.setText(f"Saved {self._export_display_path(worker.path)}")
            self.status.show()
        worker.deleteLater()

    def _refresh_selection(self, start: int):
        selected = tuple(control.index for control in self.selection_controls[:start])
        for index in range(start, len(self.selection_controls)):
            control = self.selection_controls[index]
            items = self._plan.selections[index].items
            try:
                control.set_items(items(selected) if callable(items) else items)
            except _PREVIEW_ERRORS as error:
                for unavailable in self.selection_controls[index:]:
                    unavailable.hide()
                self._show_error(error)
                return
            selected += (control.index,)
        self._draw_tr(selected)

    def _show_full_tr(self):
        if self._duration_ms is not None:
            for plot in (self._plots[-1], self._overlay_plot):
                plot.setXRange(0, self._duration_ms, padding=0)

    def _change_view(self, overlay):
        source, target = self._plots[-1], self._overlay_plot
        if not overlay:
            source, target = target, source
        span = source.viewRange()[0]
        self._charts.setCurrentWidget(self.overlay_chart if overlay else self.chart)
        target.setXRange(*span, padding=0)
        self.overlay_button.setText("Separate traces" if overlay else "Overlay traces")
        self.overlay_button.setToolTip(
            "Show separate traces in their original units." if overlay
            else "Show all traces together, each scaled to its own peak."
        )

    def _set_trace(self, index, times, values):
        self._curves[index].setData(times, values)
        peak = float(np.max(np.abs(values), initial=0))
        self._overlay_curves[index].setData(times, values / peak * 100 if peak else values)
        return peak

    def _show_full_scale(self, index, peak, full_scale):
        plot = self._plots[index]
        lines = self._full_scale_lines[index]
        if full_scale is None or not np.isfinite(full_scale) or not np.isfinite(peak):
            for line in lines:
                line.hide()
            plot.enableAutoRange(axis="y")
            return

        upper = lines[0]
        upper.setValue(full_scale)
        upper.show()
        upper.label.setFormat(f"100% · Nominal peak {100 * peak / full_scale:.1f}%")
        extent = max(peak, full_scale)
        bottom = 0
        if index:
            lower = lines[1]
            lower.setValue(-full_scale)
            lower.show()
            bottom = -extent
        plot.setYRange(bottom, extent, padding=0.08)

    def _show_error(self, error):
        self.status.setText(str(error) or type(error).__name__)
        self.status.show()
        self._charts.hide()
        self.preparation_key.hide()
        self.overlay_button.setEnabled(False)
        self.reset_zoom.setEnabled(False)

    def _draw_tr(self, selected: tuple[int, ...]):
        try:
            sequence = self._plan.build(selected)
            duration_ms = sum(sequence.block_durations.values()) * 1e3
            if duration_ms <= 0:
                raise ValueError("This segment has no duration.")
            gx, gy, gz, rf = sequence.waveforms(append_RF=True)
            adc_times, adc_values, preparation = _adc_and_preparation(sequence, duration_ms)
            rf_reference = sequence.definitions.get("RFReferenceHzPerUnit")
            if rf_reference is not None and (not np.isfinite(rf_reference) or rf_reference <= 0):
                raise ValueError("The RF reference must be positive.")
        except _PREVIEW_ERRORS as error:
            self._show_error(error)
            return

        self.status.hide()
        self._charts.show()
        self.preparation_key.setVisible(preparation is not None)
        self.overlay_button.setEnabled(True)
        self.reset_zoom.setEnabled(True)
        rf_label = "RF (% full scale)" if rf_reference is not None else "RF amplitude"
        self._plots[0].setLabel("left", rf_label, units="" if rf_reference is not None else "Hz", color="#364d62")
        gradient_to_mt_per_m = 1e3 / sequence.system.gamma
        rf_amplitude = np.abs(rf[1])
        if rf_reference is not None:
            rf_amplitude *= 100 / rf_reference
        traces = [(rf[0], rf_amplitude)]
        traces.extend((times, values.real * gradient_to_mt_per_m) for times, values in (gx, gy, gz))
        rf_full_scale = 100.0 if rf_reference is not None else self._rf_full_scale_hz
        full_scales = (rf_full_scale, *self._gradient_full_scales_mt_per_m)
        for index, ((times, amplitude), full_scale) in enumerate(zip(traces, full_scales, strict=True)):
            times_ms = times.real * 1e3
            start = end = 0
            if self._plan.preserve_boundary and len(times_ms):
                if isclose(times_ms[0], 0, abs_tol=1e-6):
                    start = amplitude[0]
                if isclose(times_ms[-1], duration_ms, abs_tol=1e-6):
                    end = amplitude[-1]
            peak = self._set_trace(index, np.r_[0, times_ms, duration_ms], np.r_[start, amplitude, end])
            self._show_full_scale(index, peak, full_scale)
        self._set_trace(len(self._curves) - 1, adc_times, adc_values)
        for region in self._preparations:
            if preparation is not None:
                region.setRegion(preparation)
            region.setVisible(preparation is not None)
        if self._duration_ms is None or not isclose(duration_ms, self._duration_ms, abs_tol=1e-6):
            self._duration_ms = duration_ms
            for plot in (self._plots[-1], self._overlay_plot):
                plot.setLimits(xMin=0, xMax=duration_ms)
            self._show_full_tr()
