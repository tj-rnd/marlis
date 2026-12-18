"""Shared pyqtgraph rendering for live and historical result panes."""

from dataclasses import replace
from math import floor

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QGraphicsLineItem, QGridLayout, QPushButton, QSizePolicy, QToolTip, QWidget
import pyqtgraph as pg


_GRAYSCALE = pg.colormap.makeMonochrome()


class ResultPlots:
    """Render curves, image planes and diagnostic figures into a plot layout."""

    _comparison = None

    def _reset_charts(self):
        for chart, item, _ in self._charts:
            if isinstance(item, _ResultImageItem):
                item.clear_sample_hover()
            if self._comparison is None:
                self.plots.removeWidget(chart)
            chart.hide()
            chart.close()
            chart.deleteLater()
        if self._comparison is not None:
            self.plots.removeWidget(self._comparison)
            self._comparison.hide()
            self._comparison.deleteLater()
            self._comparison = None
        self._charts.clear()
        self._image_colorbar = None

    def _render_figure(self, figure):
        if self._charts and self._charts[0][0].getAxis("bottom").isVisible():
            self._reset_charts()
        if not self._charts:
            chart = pg.PlotWidget(background="w")
            chart.setAspectLocked()
            chart.hideAxis("left")
            chart.hideAxis("bottom")
            item = pg.ImageItem(axisOrder="row-major")
            chart.addItem(item)
            self.plots.addWidget(chart, 1)
            self._charts.append((chart, item, None))
        chart, item, _ = self._charts[0]
        item.setImage(figure[::-1], autoLevels=False, levels=None)
        chart.autoRange()

    def _render_image(self, image):
        if self._charts:
            chart, _, fit = self._charts[0]
            if (self._comparison is not None or fit is not None or not chart.getAxis("bottom").isVisible()
                    or not _matches_scale(self._image_colorbar, image)):
                self._reset_charts()
        if not self._charts:
            chart, item, self._image_colorbar = _new_image_plot(image)
            self.plots.addWidget(chart, 1)
            self._charts.append((chart, item, None))
        chart, item, _ = self._charts[0]
        _draw_image(chart, item, self._image_colorbar, image)

    def _render_comparison(self, raw, denoised, qc, *, q_corrected=None):
        stages = [("Raw", raw)]
        if q_corrected is not None:
            stages.append(("Q-corrected", q_corrected))
        stages.append(("SNRAware", denoised))
        levels = (min(image.levels[0] for _, image in stages),
                  max(image.levels[1] for _, image in stages))
        images = tuple(replace(image, title=label, levels=levels) for label, image in stages)
        comparison = self._comparison
        if (comparison is None or len(comparison.panels) != len(images)
                or any(not _matches_scale(bar, image)
                       for (_, _, bar), image in zip(comparison.panels, images, strict=True))):
            self._reset_charts()
            comparison = self._comparison = _ImageComparison(images)
            self.plots.addWidget(comparison, 1)
            self._charts.extend((chart, item, None) for chart, item, _ in comparison.panels)
            self._image_colorbar = comparison.panels[0][2]
        comparison.update_images(images, qc)

    def _render_curves(self, curves):
        styles = [(np.iscomplexobj(curve.y), curve.point_name, tuple(marker.label for marker in curve.markers),
                   tuple(trace.label for trace in curve.traces), curve.y_range, curve.fixed_units)
                  for curve in curves]
        if len(self._charts) != len(curves) or any(
            fit is None or chart.property("curveStyle") != style
            for (chart, _, fit), style in zip(self._charts, styles, strict=True)
        ):
            self._reset_charts()
            for style in styles:
                has_components, point_name, marker_labels, trace_labels, y_range, fixed_units = style
                chart = pg.PlotWidget(background="w")
                chart.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                chart.showGrid(x=True, y=True, alpha=0.12)
                for name in ("left", "bottom"):
                    axis = chart.getAxis(name)
                    axis.setPen("#405a72")
                    axis.setTextPen("#293340")
                    if fixed_units:
                        axis.enableAutoSIPrefix(False)
                chart.setProperty("curveStyle", style)
                if y_range is not None:
                    chart.setYRange(*y_range, padding=0)
                if has_components or point_name or marker_labels or trace_labels:
                    legend = chart.addLegend(offset=(-10, 8), labelTextColor="#293340",
                                             brush=pg.mkBrush(255, 255, 255, 230))
                    if point_name:
                        legend.setColumnCount(1 + len(marker_labels))
                        chart.plotItem.vb.setDefaultPadding(0.12)
                    elif len(trace_labels) > 8:
                        legend.setColumnCount(min(4, (len(trace_labels) + 7) // 8))
                if trace_labels:
                    for label in trace_labels:
                        chart.plot(name=label)
                        chart.plot().setZValue(1)
                    item, fit = chart.listDataItems()[:2]
                else:
                    item = chart.plot(name="Magnitude" if has_components else point_name,
                                      pen=pg.mkPen("#145979", width=2))
                    fit = chart.plot(pen=pg.mkPen("#ba541e", width=2))
                    if has_components:
                        chart.plot(name="Real", pen=pg.mkPen("#a1490b", width=2))
                        chart.plot(name="Imaginary", pen=pg.mkPen("#6947a5", width=2, style=Qt.PenStyle.DashLine))
                    for label in marker_labels:
                        chart.plot(name=label, pen=None)
                self.plots.addWidget(chart, 1)
                self._charts.append((chart, item, fit))
        for (chart, item, fit), curve, style in zip(self._charts, curves, styles, strict=True):
            chart.setTitle(curve.title, color="#293340")
            chart.setLabel("bottom", curve.x_label, color="#293340")
            chart.setLabel("left", curve.y_label, color="#293340")
            if chart.plotItem.legend is not None:
                chart.plotItem.legend.setVisible(curve.show_legend)
            if curve.traces:
                self._render_traces(chart, curve.traces)
                continue

            has_components, point_name, *_ = style
            overlays = chart.listDataItems()[2:]
            if has_components:
                real, imaginary = overlays[:2]
                overlays = overlays[2:]
                item.setData(curve.x, np.abs(curve.y))
                real.setData(curve.x, curve.y.real)
                imaginary.setData(curve.x, curve.y.imag)
            else:
                item.setData(curve.x, curve.y)
            if curve.fit is None:
                item.setPen(pg.mkPen("#145979", width=2))
                item.setSymbol("o" if point_name and np.isfinite(curve.y).any() else None)
                if point_name:
                    item.setSymbolSize(8)
                    item.setSymbolBrush("#145979")
                    item.setSymbolPen(pg.mkPen("#ffffff", width=1))
                fit.clear()
            else:
                item.setPen(None)
                item.setSymbol("o")
                item.setSymbolSize(6)
                item.setSymbolBrush("#145979")
                fit.setData(*curve.fit)
            for overlay, marker in zip(overlays, curve.markers, strict=True):
                overlay.setData(
                    [marker.x], [marker.y], symbol=marker.symbol, symbolSize=marker.size,
                    symbolPen=pg.mkPen(marker.color, width=2),
                    symbolBrush=pg.mkBrush(marker.color),
                )

    def _render_traces(self, chart, traces):
        items = chart.listDataItems()
        styles = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine, Qt.PenStyle.DashDotLine)
        for index, (trace, profile, segment) in enumerate(zip(traces, items[::2], items[1::2], strict=True)):
            style = styles[index % len(styles)]
            profile.setData(
                trace.x, trace.y, pen=pg.mkPen(trace.color, width=2, style=style) if trace.line else None,
                symbol="o" if trace.points else None, symbolSize=6,
                symbolPen=pg.mkPen("#ffffff", width=1), symbolBrush=pg.mkBrush(trace.color),
            )
            width = trace.measurement
            if width is None:
                segment.clear()
            else:
                segment.setData(
                    [width.left_x, width.right_x], [width.y, width.y],
                    pen=pg.mkPen(trace.color, width=3, style=style), symbol=("o" if index % 2 == 0 else "s"),
                    symbolSize=7, symbolPen=pg.mkPen("#ffffff", width=1), symbolBrush=pg.mkBrush(trace.color),
                )


def _matches_scale(bar, image):
    if image.colorbar_label is None:
        return bar is None
    return bar is not None and bar.property("fitTickLabels") == image.colorbar_fit_labels


def _color_map(image):
    return _GRAYSCALE if image.color_map == "grayscale" else pg.colormap.get(image.color_map)


class _ResultImageItem(pg.ImageItem):
    def __init__(self):
        super().__init__(axisOrder="row-major")
        self._hover_image = None
        self._hover_position = None
        self._kspace_center_lines = ()

    def set_kspace_center_visible(self, visible):
        if not visible:
            for line in self._kspace_center_lines:
                line.hide()
            return
        if not self._kspace_center_lines:
            pen = pg.mkPen((94, 219, 213, 180), width=1, cosmetic=True)
            self._kspace_center_lines = tuple(QGraphicsLineItem(self) for _ in range(2))
            for line in self._kspace_center_lines:
                line.setPen(pen)
                line.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        # Image-local geometry keeps both lines within the sampled grid.
        rect = self.boundingRect()
        center = rect.center()
        horizontal, vertical = self._kspace_center_lines
        horizontal.setLine(rect.left(), center.y(), rect.right(), center.y())
        vertical.setLine(center.x(), rect.top(), center.x(), rect.bottom())
        horizontal.show()
        vertical.show()

    def set_sample_hover_image(self, image):
        self._hover_image = image if image.sample_magnitude_mv is not None else None
        if self._hover_image is None:
            self.clear_sample_hover()
        elif self._hover_position is not None:
            self._show_sample_hover(*self._hover_position)

    def clear_sample_hover(self):
        if self._hover_position is not None:
            QToolTip.hideText()
            self._hover_position = None

    def hoverEvent(self, event):
        super().hoverEvent(event)
        if event.isExit():
            self.clear_sample_hover()
        elif self._hover_image is not None:
            self._show_sample_hover(event.scenePos(), event.screenPos().toPoint())

    def _show_sample_hover(self, scene_position, screen_position):
        view = self.getViewBox()
        point = self.mapFromScene(scene_position)
        row, column = floor(point.y()), floor(point.x())
        image = self._hover_image
        samples = image.sample_magnitude_mv
        if (view is None or not view.sceneBoundingRect().contains(scene_position)
                or not (0 <= row < samples.shape[0] and 0 <= column < samples.shape[1])):
            self.clear_sample_hover()
            return
        if image.acquired_rows is not None and not image.acquired_rows[row]:
            text = "Unacquired sample"
        else:
            text = f"{samples[row, column]:.3g} mV"
        QToolTip.showText(screen_position, text, self.getViewWidget())
        self._hover_position = (scene_position, screen_position)


def _new_image_plot(image):
    chart = pg.PlotWidget(background="w")
    chart.setAspectLocked()
    for name in ("left", "bottom"):
        chart.getAxis(name).setPen("#405a72")
        chart.getAxis(name).setTextPen("#293340")
    item = _ResultImageItem()
    chart.addItem(item)
    bar = None
    if image.colorbar_label is not None:
        bar = pg.ColorBarItem(values=image.levels, width=16, colorMap=_color_map(image),
                              interactive=False, colorMapMenu=False, pen="#405a72")
        bar.setProperty("fitTickLabels", image.colorbar_fit_labels)
        if image.colorbar_fit_labels:
            bar.axis.setWidth()
            bar.axis.enableAutoSIPrefix(False)
        bar.axis.setPen("#405a72")
        bar.axis.setTextPen("#293340")
        bar.setImageItem(item, insert_in=chart.getPlotItem())
    return chart, item, bar


def _draw_image(chart, item, bar, image, *, fit_axes=True):
    if fit_axes and (chart.getAxis("bottom").labelText, chart.getAxis("left").labelText) != (
        image.x_label, image.y_label,
    ):
        chart.enableAutoRange()
    chart.setTitle(image.title, color="#293340")
    chart.setLabel("bottom", image.x_label, color="#293340")
    chart.setLabel("left", image.y_label, color="#293340")
    if bar is not None:
        ticks = image.colorbar_ticks
        labels = None
        if ticks is not None:
            count = len(set(ticks))
            for precision in range(4, 18):
                labels = [(value, f"{value:.{precision}g}") for value in ticks]
                if len({label for _, label in labels}) == count:
                    break
        bar.axis.setLabel(image.colorbar_label, color="#293340")
        if image.colorbar_fit_labels and labels:
            font = chart.font()
            metrics = QFontMetrics(font)
            width = max(metrics.horizontalAdvance(label) for _, label in labels)
            # Reserve room before AxisItem clips tick labels against its bounds.
            bar.axis.setStyle(tickFont=font, autoExpandTextSpace=False, tickTextWidth=width + 6,
                              hideOverlappingLabels=False)
        bar.axis.setTicks(None if labels is None else [labels])
        bar.setColorMap(_color_map(image))
        bar.setLevels(image.levels)
    item.setImage(image.magnitude, autoLevels=False, levels=image.levels)
    item.setRect(*image.extent)
    item.set_kspace_center_visible(image.show_kspace_center)
    item.set_sample_hover_image(image)


class _ImageComparison(QWidget):
    def __init__(self, images):
        super().__init__()
        self.panels = tuple(_new_image_plot(image) for image in images)
        self._geometry = None
        self._qc = ()
        self.qc_button = QPushButton("QC")
        self.qc_button.setObjectName("snrawareQcButton")
        self.qc_button.clicked.connect(self._open_qc)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.qc_button, 0, len(images) - 1, Qt.AlignmentFlag.AlignRight)
        layout.setRowStretch(1, 1)
        for index, (chart, _, bar) in enumerate(self.panels):
            # Keep tick changes from resizing individual linked viewports.
            chart.getAxis("left").setStyle(autoExpandTextSpace=False)
            if bar is not None:
                bar.axis.setStyle(autoExpandTextSpace=False)
            layout.addWidget(chart, 1, index)
            layout.setColumnStretch(index, 1)
        raw = self.panels[0][0]
        for chart, _, _ in self.panels[1:]:
            chart.setXLink(raw)
            chart.setYLink(raw)

    def update_images(self, images, qc):
        raw = images[0]
        geometry = (raw.x_label, raw.y_label, raw.extent)
        for (chart, item, bar), image in zip(self.panels, images, strict=True):
            _draw_image(chart, item, bar, image, fit_axes=False)
        if self._geometry != geometry:
            self._geometry = geometry
            self.panels[0][0].autoRange()
        self._qc = qc
        self.qc_button.setText("QC" if qc else "QC unavailable")
        self.qc_button.setAccessibleName("SNRAware QC" if qc else "SNRAware QC unavailable")
        self.qc_button.setToolTip("Open normalization and denoising quality control."
                                  if qc else "No saved quality control for this result.")
        self.qc_button.setEnabled(bool(qc))

    def _open_qc(self):
        from snraware.desktop_views import SnrawareQCDialog

        dialog = SnrawareQCDialog(self._qc, self.window())
        dialog.show()
