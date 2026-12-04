"""Select a result view and browse its acquisitions, planes or repetitions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import prod

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox, QWidget,
)

from snraware.comparison import SnrawareComparison

from .t1_color_scale import ADC_COLOR_UNIT, AdcColorScaleDialog, T1ColorScale, T1ColorScaleDialog
from .workflows import ResultView, VolumeView, WindowSeries


# Reorder [Z, Y, X] array axes and XYZ metadata to match each displayed plane.
_PLANE_ORDERS = {
    "XZ": ((1, 0, 2), (0, 2, 1)),
    "YZ": ((2, 0, 1), (1, 2, 0)),
}


_PADDING_THREADS = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spds-zero-padding")
_MAX_PADDED_VOXELS = 2 ** 21
DEFAULT_FIELD_PADDING = 2
_RELAXOMETRY_COLOR_DEFAULTS = {
    "t1_map": ("T₁", T1ColorScale(manual_limits_ms=(80, 450))),
    "t2_map": ("T₂", T1ColorScale(manual_limits_ms=(80, 450))),
}


class ResultNavigation(QWidget):
    view_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = QComboBox()
        self.mode.setAccessibleName("Result view")
        self.group_item = QComboBox()
        self.group_item.setAccessibleName("Direction image")
        self.group_item.setMinimumWidth(150)
        self.group_item.currentIndexChanged.connect(self._select_group_item)
        self.component = QComboBox()
        self.component.setAccessibleName("Image component")
        self.component.addItems(["Magnitude", "Phase"])
        self.component.currentIndexChanged.connect(self._display)
        self.plane = QComboBox()
        self.plane.setAccessibleName("Slice plane")
        self.plane.addItems(["XY", *_PLANE_ORDERS])
        self.plane.currentIndexChanged.connect(self._display)
        self.padding_factor = QSpinBox()
        self.padding_factor.setRange(1, 4)
        self.padding_factor.setPrefix("×")
        self.padding_factor.setSpecialValueText("×1 (original)")
        self.padding_factor.setKeyboardTracking(False)
        self.padding_factor.setAccessibleName("Zero padding factor")
        self.padding_factor.setToolTip("Zero-fill k-space before fitting the display map.")
        self.padding_factor.valueChanged.connect(self._display)
        self.padding_label = QLabel("Zero padding")
        self.padding_label.setBuddy(self.padding_factor)
        self._padding_job = None
        self._padding_timer = QTimer(self)
        self._padding_timer.setInterval(80)
        self._padding_timer.timeout.connect(self._finish_padding)
        self.interpolation_factor = QSpinBox()
        self.interpolation_factor.setRange(1, 8)
        self.interpolation_factor.setPrefix("×")
        self.interpolation_factor.setSpecialValueText("×1 (off)")
        self.interpolation_factor.setKeyboardTracking(False)
        self.interpolation_factor.setAccessibleName("Interpolation factor")
        self.interpolation_factor.valueChanged.connect(self._display)
        self.interpolation_label = QLabel("Interpolation")
        self.interpolation_label.setBuddy(self.interpolation_factor)
        self.relaxometry_color_scale_button = QPushButton()
        self.relaxometry_color_scale_button.clicked.connect(self._edit_map_color_scale)
        self.legend = QCheckBox("Show legend")
        self.legend.toggled.connect(self._display)
        self.index = QSlider(Qt.Orientation.Horizontal)
        self.label = QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.mode)
        row.addWidget(self.group_item)
        row.addWidget(self.component)
        row.addWidget(self.plane)
        row.addWidget(self.padding_label)
        row.addWidget(self.padding_factor)
        row.addWidget(self.interpolation_label)
        row.addWidget(self.interpolation_factor)
        row.addWidget(self.index, 1)
        row.addWidget(self.label)
        row.addWidget(self.relaxometry_color_scale_button)
        row.addWidget(self.legend)
        self.mode.currentIndexChanged.connect(self._display)
        self.index.valueChanged.connect(self._display)
        self.clear()

    def clear(self, *, padding_factor=DEFAULT_FIELD_PADDING, preserve_relaxometry_color_scale=False):
        if self._padding_job is not None:
            self._padding_job[2].cancel()
        self._padding_job = self._padding_result = None
        self._padding_timer.stop()
        self._acquisitions: list[tuple[str, ResultView]] = []
        self._window_series: WindowSeries | None = None
        self._summaries: tuple[tuple[str, ResultView], ...] = ()
        self._volume: VolumeView | None = None
        self._series: list[VolumeView] = []
        self._groups: dict[str, dict[str, VolumeView]] = {}
        self._snraware: dict[int | str, SnrawareComparison] = {}
        self._selection: dict[str, str] = {}
        self._slice_plane = "XY"
        self._slice_positions: dict[str, tuple[int, int]] = {}
        if not preserve_relaxometry_color_scale:
            self._relaxometry_color_scales = {key: scale for key, (_, scale) in _RELAXOMETRY_COLOR_DEFAULTS.items()}
            self._adc_color_limits = None
        self._map_color_key = None
        self._native_color_limits = None
        self.relaxometry_color_scale_button.hide()
        self.group_item.hide()
        self.component.hide()
        self.plane.hide()
        self.padding_label.hide()
        self.padding_factor.hide()
        with QSignalBlocker(self.padding_factor):
            self.padding_factor.setValue(padding_factor)
        self.interpolation_label.hide()
        self.interpolation_factor.hide()
        with QSignalBlocker(self.interpolation_factor):
            self.interpolation_factor.setValue(1)
        self.legend.hide()
        self.mode.setMinimumWidth(0)
        with QSignalBlocker(self.mode), QSignalBlocker(self.index), QSignalBlocker(self.component):
            self.mode.clear()
            self.index.setRange(1, 1)
            self.component.setCurrentIndex(0)
        with QSignalBlocker(self.group_item):
            self.group_item.clear()
        with QSignalBlocker(self.plane), QSignalBlocker(self.legend):
            self.plane.setCurrentIndex(0)
            self.legend.setChecked(False)
        self.hide()

    def add_acquisition(self, label: str, view: ResultView):
        follow = self.index.value() == self.index.maximum()
        self._acquisitions.append((label, view))
        with QSignalBlocker(self.mode), QSignalBlocker(self.index):
            if self.mode.count() == 0:
                self.mode.addItem("Acquisitions")
            count = len(self._acquisitions)
            self.index.setMaximum(count)
            if follow:
                self.index.setValue(count)
        self._display()
        self.show()

    def show_window_series(self, series: WindowSeries):
        follow = self.index.value() == self.index.maximum()
        self._window_series = series
        with QSignalBlocker(self.mode), QSignalBlocker(self.index):
            if self.mode.count() == 0:
                self.mode.addItem("ADC windows")
            self.index.setRange(1, series.count)
            if follow:
                self.index.setValue(series.count)
        self._display()
        self.show()

    def show_summaries(
        self, summaries: tuple[tuple[str, ResultView], ...], *,
        replace_acquisitions: bool = False, initial_summary: str | None = None,
    ):
        if replace_acquisitions:
            self.clear()
        self._summaries = summaries
        labels = [label for label, _ in summaries]
        selected = labels.index(initial_summary) if initial_summary in labels else 0
        with QSignalBlocker(self.mode):
            first_summary = self.mode.count()
            self.mode.addItems(labels)
            self.mode.setCurrentIndex(first_summary + selected)
        self._display()
        self.show()

    @property
    def has_acquisitions(self) -> bool:
        return bool(self._acquisitions)

    @property
    def has_volume_series(self) -> bool:
        return bool(self._series or self._groups)

    def add_series_volume(self, label: str, view: VolumeView):
        follow = self.mode.currentIndex() == self.mode.count() - 1
        self._series.append(view)
        with QSignalBlocker(self.mode), QSignalBlocker(self.index):
            self.mode.addItem(label)
            if len(self._series) == 1:
                self.mode.setMinimumWidth(150)
                count = view.image.shape[0]
                self.index.setRange(1, count)
                self.index.setValue(count // 2 + 1)
            if follow:
                self.mode.setCurrentIndex(self.mode.count() - 1)
        self._display()
        self.show()

    def add_group_volume(self, group: str, label: str, view: VolumeView):
        selected_group = self.mode.currentText()
        first = not self._groups
        new_group = group not in self._groups
        follow = first or self.mode.currentIndex() == len(self._groups) - 1
        entries = self._groups.setdefault(group, {})
        selected = self._selection.get(group)
        if not entries or (selected == next(reversed(entries)) and label not in entries):
            self._selection[group] = label
        entries[label] = view
        with QSignalBlocker(self.mode), QSignalBlocker(self.index):
            if new_group:
                self.mode.addItem(group)
                if follow:
                    self.mode.setCurrentIndex(self.mode.count() - 1)
            if first:
                count = view.image.shape[0]
                self.index.setRange(1, count)
                self.index.setValue(count // 2 + 1)
        if group == self.mode.currentText() or selected_group != self.mode.currentText():
            self._display()
        self.show()

    def _select_group_item(self):
        group = self.mode.currentText()
        if group in self._groups:
            self._selection[group] = self.group_item.currentText()
        self._display()

    def _set_group_items(self, names: list[str], selected: str, accessible_name: str):
        self.group_item.setAccessibleName(accessible_name)
        with QSignalBlocker(self.group_item):
            if names != [self.group_item.itemText(i) for i in range(self.group_item.count())]:
                self.group_item.clear()
                self.group_item.addItems(names)
            if selected in names:
                self.group_item.setCurrentText(selected)

    def show_volume(self, view: VolumeView):
        if self._volume is None:
            count = view.image.shape[0]
            with QSignalBlocker(self.mode), QSignalBlocker(self.index):
                self.mode.addItems(["Image", "K-space (log)"])
                self.index.setRange(1, count)
                self.index.setValue(count // 2 + 1)
        self._volume = view
        self._display()
        self.show()

    def show_selected(self):
        self._display()

    def show_snraware(self, comparisons: dict[int | str, SnrawareComparison]):
        self._snraware = comparisons
        self._display()

    def _edit_map_color_scale(self):
        key = self._map_color_key
        if key is None:
            return
        if key == "adc":
            dialog = AdcColorScaleDialog(self._adc_color_limits or self._native_color_limits, self)
        else:
            quantity, _ = _RELAXOMETRY_COLOR_DEFAULTS[key]
            dialog = T1ColorScaleDialog(
                self._native_color_limits[1], self._relaxometry_color_scales[key], self, quantity=quantity,
            )
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                if key == "adc":
                    self._adc_color_limits = dialog.limits()
                else:
                    self._relaxometry_color_scales[key] = dialog.scale()
                self._display()
        finally:
            dialog.deleteLater()

    def _apply_map_color_scale(self, view: ResultView, volume: VolumeView | None) -> ResultView:
        adc = volume is not None and volume.adc_map and volume.comparison_key == "adc"
        relaxometry = volume is not None and volume.field_map_levels is not None
        key = volume.comparison_key if adc or relaxometry else None
        if not adc and key not in _RELAXOMETRY_COLOR_DEFAULTS:
            self._map_color_key = None
            self._native_color_limits = None
            self.relaxometry_color_scale_button.hide()
            return view

        self._map_color_key = key
        self._native_color_limits = view.image.levels
        if adc:
            quantity, unit = "ADC", ADC_COLOR_UNIT
            limits = self._adc_color_limits or self._native_color_limits
        else:
            # The relaxometry plane carries the maximum across the full volume and comparison stages.
            quantity, _ = _RELAXOMETRY_COLOR_DEFAULTS[key]
            unit = "ms"
            limits = self._relaxometry_color_scales[key].limits(self._native_color_limits[1])
        low, high = limits
        self.relaxometry_color_scale_button.setText(f"{quantity} color scale…")
        self.relaxometry_color_scale_button.setObjectName(f"{key.removesuffix('_map')}ColorScaleButton")
        self.relaxometry_color_scale_button.setToolTip(f"Change the display range ({low:.5g}–{high:.5g} {unit}).")
        self.relaxometry_color_scale_button.show()
        if adc and limits == self._native_color_limits:
            return view
        ticks = tuple(low * (1 - fraction) + high * fraction for fraction in (0, .25, .5, .75, 1))
        return replace(
            view,
            image=replace(view.image, levels=limits, colorbar_ticks=ticks),
            q_corrected_image=(replace(view.q_corrected_image, levels=limits, colorbar_ticks=ticks)
                               if view.q_corrected_image is not None else None),
            denoised_image=(replace(view.denoised_image, levels=limits, colorbar_ticks=ticks)
                            if view.denoised_image is not None else None),
        )

    def _volume_plane(self, volume, index, *, kspace=False, phase=False, array_order=None,
                      interpolation_factor=1):
        comparison = self._snraware.get(volume.comparison_key)
        if comparison is not None and array_order is not None:
            comparison = replace(
                comparison,
                image=comparison.image.transpose(array_order),
                raw=None if comparison.raw is None else comparison.raw.transpose(array_order),
                q_corrected=None if comparison.q_corrected is None else comparison.q_corrected.transpose(array_order),
            )
        return volume.plane(index, kspace=kspace, phase=phase, comparison=comparison,
                            interpolation_factor=interpolation_factor)

    def _padded_volume(self, volume):
        factor = self.padding_factor.value()
        if volume.zero_fill is None or factor == 1:
            return volume, "", False
        if prod(size * factor if size > 1 else size for size in volume.image.shape) > _MAX_PADDED_VOXELS:
            return volume, "Padded grid is too large for the viewer. Choose a lower factor.", False
        cached = self._padding_result
        if cached is not None and cached[0] is volume and cached[1] == factor:
            _, _, image, detail = cached
            return (replace(volume, image=image) if image is not None else volume), detail, False
        pending = self._padding_job
        if pending is None or pending[0] is not volume or pending[1] != factor:
            if pending is not None:
                pending[2].cancel()
            future = _PADDING_THREADS.submit(volume.zero_fill, factor)
            self._padding_job = volume, factor, future
            self._padding_timer.start()
        return volume, f"Calculating zero padding ×{factor}…", True

    def _finish_padding(self):
        if self._padding_job is None:
            return
        volume, factor, future = self._padding_job
        if not future.done():
            return
        self._padding_job = None
        self._padding_timer.stop()
        try:
            self._padding_result = volume, factor, future.result(), ""
        except Exception as error:
            self._padding_result = volume, factor, None, f"Could not zero-pad the display: {error}"
        self._display()

    def _series_plane(self, volume: VolumeView, *, phase: bool) -> ResultView:
        volume, padding_detail, padding_pending = self._padded_volume(volume)
        plane = self.plane.currentText() if volume.orthogonal_planes else "XY"
        array_order = None
        if plane != "XY":
            array_order, spatial_order = _PLANE_ORDERS[plane]
            volume = replace(volume, image=volume.image.transpose(array_order),
                             fov_m=tuple(volume.fov_m[axis] for axis in spatial_order),
                             axes="".join(volume.axes[axis] for axis in spatial_order))

        factor = self.interpolation_factor.value() if volume.allow_interpolation and not padding_pending else 1
        count = volume.slice_count(factor)
        position = (self.index.value(), self.index.maximum())
        if self._slice_plane != plane:
            self._slice_positions[self._slice_plane] = position
            self._slice_plane = plane
            position = self._slice_positions.get(plane, (count // 2 + 1, count))
        previous, previous_count = position
        if previous_count != count:
            # Retain the nearest physical slice when the spacing changes.
            previous = (round((previous - 1) * (count - 1) / (previous_count - 1)) + 1
                        if previous_count > 1 else count // 2 + 1)
        with QSignalBlocker(self.index):
            self.index.setRange(1, count)
            self.index.setValue(previous)
        value = self.index.value()
        axis = volume.axes[2].upper() if volume.orthogonal_planes else "Image"
        self.index.setEnabled(count > 1)
        self.index.setAccessibleName(f"{axis} slice")
        self.label.setText(f"{axis} slice {value} / {count}")
        view = self._volume_plane(volume, value - 1, phase=phase, array_order=array_order,
                                  interpolation_factor=factor)
        if padding_detail:
            view = replace(view, detail=" · ".join(filter(None, (view.detail, padding_detail))))
        return view

    def _display(self):
        mode = self.mode.currentIndex()
        if mode < 0:
            return
        value, count = self.index.value(), self.index.maximum()
        if self._window_series is not None:
            label, view = self._window_series.at(value - 1)
            self.index.setAccessibleName("ADC window index")
            self.index.show()
            self.index.setEnabled(count > 1)
            self.label.setText(f"{label} · {value} / {count}")
            self.label.show()
            self.view_changed.emit(self._apply_map_color_scale(view, None))
            return
        groups = self._groups
        group = self.mode.currentText()
        group_visible = group in groups
        series = self._series[mode] if mode < len(self._series) else None
        volume = series
        acquisition_visible = mode == 0 and bool(self._acquisitions)
        self.group_item.setVisible(group_visible)
        phase_available = series is not None and series.show_phase
        self.component.setVisible(phase_available)
        self.plane.setVisible(series is not None and series.orthogonal_planes)
        can_pad = series is not None and series.zero_fill is not None
        self.padding_label.setVisible(can_pad)
        self.padding_factor.setVisible(can_pad)
        can_interpolate = series is not None and series.allow_interpolation
        self.interpolation_label.setVisible(can_interpolate)
        self.interpolation_factor.setVisible(can_interpolate)
        dense_legend = False
        indexed = self._volume is not None or series is not None or group_visible or acquisition_visible
        self.index.setVisible(indexed)
        self.index.setEnabled(count > 1)
        self.label.setVisible(indexed)
        if group_visible:
            entries = groups[group]
            self._set_group_items(list(entries), self._selection[group], "Direction image")
            self.index.setAccessibleName("Image slice")
            self.label.setText(f"Image slice {value} / {count}")
            volume = entries[self._selection[group]]
            view = self._volume_plane(volume, value - 1)
        elif series is not None:
            phase = phase_available and self.component.currentIndex() == 1
            view = self._series_plane(series, phase=phase)
        elif self._volume is not None:
            kspace = mode == 1
            volume = None if kspace else self._volume
            self.index.setAccessibleName("Phase encode 2" if kspace else "Image slice")
            self.label.setText(f"{self.index.accessibleName()} {value} / {count}")
            view = self._volume_plane(self._volume, value - 1, kspace=kspace)
        elif acquisition_visible:
            self.index.setAccessibleName("Acquisition index")
            label, view = self._acquisitions[value - 1]
            self.label.setText(f"{label} · {value} / {count}")
        else:
            offset = len(groups) or len(self._series) or int(bool(self._acquisitions))
            _, view = self._summaries[mode - offset]
            if view.axis_views:
                entries = dict(view.axis_views)
                self._set_group_items(list(entries), self.group_item.currentText(), "Projection axis")
                self.group_item.show()
                view = entries[self.group_item.currentText()]
            if view.repetitions:
                repetitions = len(view.repetitions)
                with QSignalBlocker(self.index):
                    self.index.setRange(1, repetitions)
                repetition = self.index.value()
                self.index.setAccessibleName("Echo-train repetition")
                self.index.setVisible(repetitions > 1)
                self.index.setEnabled(repetitions > 1)
                self.label.setVisible(repetitions > 1)
                self.label.setText(f"Repetition {repetition} / {repetitions}")
                curves = view.repetitions[repetition - 1]
                dense_legend = any(len(curve.traces) > 8 for curve in curves)
                if dense_legend:
                    curves = tuple(replace(curve, show_legend=self.legend.isChecked()) for curve in curves)
                view = replace(view, curves=curves)
        self.legend.setVisible(dense_legend)
        self.view_changed.emit(self._apply_map_color_scale(view, volume))
