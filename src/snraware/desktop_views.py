"""Display normalization and denoising quality control beside Cartesian results."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QLabel, QTabWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from .processing import centered_fft_reflection_indices


class SnrawareQCDialog(QDialog):
    """Inspect the reports for one or more contributing image volumes."""

    def __init__(self, reports, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SNRAware QC")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1020, 680)
        self._reports = reports
        tab_labels = ["Normalization", "Denoising"]
        if any(_recorded_background_roi(report) is not None for _, report in reports):
            tab_labels.append("Background ROI")
        self._loaded = [-1] * len(tab_labels)
        self._selection = QComboBox()
        self._selection.setAccessibleName("SNRAware QC acquisition")
        self._selection.addItems([label for label, _ in reports])
        self._selection.setVisible(len(reports) > 1)
        self._tabs = QTabWidget()
        self._panels = []
        for label in tab_labels:
            panel = QWidget()
            detail = QLabel()
            detail.setTextFormat(Qt.TextFormat.PlainText)
            detail.setWordWrap(True)
            canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
            page = QVBoxLayout(panel)
            page.addWidget(detail)
            page.addWidget(canvas, 1)
            self._tabs.addTab(panel, label)
            self._panels.append((detail, canvas))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self._selection)
        layout.addWidget(self._tabs, 1)
        layout.addWidget(buttons)
        self._selection.currentIndexChanged.connect(self._display)
        self._tabs.currentChanged.connect(self._display)
        self._display()

    def _display(self):
        tab, selected = self._tabs.currentIndex(), self._selection.currentIndex()
        if tab < 0 or selected < 0 or self._loaded[tab] == selected:
            return
        _, report = self._reports[selected]
        label, canvas = self._panels[tab]
        canvas.figure.clear()
        canonical = report.denoising.redeem_measures is not None
        if tab == 0:
            renderer = _redeem_normalization_figure if canonical else _normalization_figure
            detail = renderer(canvas.figure, report.normalization)
            if _recorded_background_roi(report) is not None:
                detail += "\nOpen Background ROI to see the region used for the histograms."
        elif tab == 1 and canonical:
            detail = _redeem_denoising_figure(canvas.figure, report.denoising, report.display_reflections_zyx)
        elif tab == 1:
            detail = _denoising_figure(canvas.figure, report.denoising)
        else:
            detail = _background_roi_figure(canvas.figure, report)
        label.setText(detail)
        self._loaded[tab] = selected
        canvas.draw_idle()


def _normalization_figure(figure, qc):
    holdout = qc.holdout_normalized
    readout_order = centered_fft_reflection_indices(qc.relative_profile.size)
    readout_label = "Readout bin (Raw image order)"
    rows = 2 if holdout is not None else 1
    axes = figure.subplots(rows, 2, squeeze=False)
    noise, profile = axes[0]
    noise.plot(qc.readout_magnitude[:, readout_order].T, color="0.82", linewidth=0.6)
    noise.plot(qc.mean_magnitude[readout_order], label="Measured mean")
    noise.plot(qc.fitted_mean_magnitude[readout_order], label="Fit")
    noise.set(title="Noise in readout image space", xlabel=readout_label, ylabel="Magnitude (ADC units)")
    noise.legend()
    profile.plot(qc.relative_profile[readout_order], label="Production fit")
    if qc.holdout_profile is not None:
        profile.plot(qc.holdout_profile[readout_order], "--", label="Held-out QC fit")
    profile.axhline(1, color="0.6", linestyle=":")
    profile.set(title="Relative noise profile q(x)", xlabel=readout_label, ylabel="Amplitude factor")
    profile.legend()
    metrics = [f"{qc.noise_count} noise readouts", f"{qc.measured_fraction:.1%} Cartesian support",
               f"Image component noise scale {qc.sigma_image:.4g}"]

    if holdout is not None:
        rms, histogram = axes[1]
        rms.plot(qc.holdout_rms_before[readout_order], color="0.55", label="Before profile correction")
        rms.plot(qc.holdout_rms_after[readout_order], label="After profile correction")
        rms.axhline(1, color="0.35", linestyle=":")
        rms.set(title="Held-out noise by readout bin", xlabel=readout_label, ylabel="RMS per component")
        rms.legend()
        bins = np.linspace(-4, 4, 41)
        for component, name in ((holdout.real, "Real"), (holdout.imag, "Imaginary")):
            counts, _ = np.histogram(component, bins)
            histogram.stairs(counts / (component.size * (bins[1] - bins[0])), bins, label=name)
        x = np.linspace(bins[0], bins[-1], 201)
        histogram.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), ":k", label="Standard normal")
        histogram.set(title="Normalized held-out noise", xlabel="Noise units", ylabel="Density")
        histogram.legend()
        metrics.append(f"Held-out RMS {np.sqrt(np.mean(np.abs(holdout)**2) / 2):.3g}")
    else:
        metrics.append("Held-out noise check unavailable")
    if qc.fit_at_bound:
        metrics.append("Noise-profile fit reached a search bound")
    return "\n".join((" · ".join(metrics), *qc.warnings))


def _denoising_figure(figure, qc):
    axes = figure.subplots(2, 3)
    # Legacy reports used the inverse FFT on every model image axis.
    order, rows, columns = _display_indices((qc.rms.size, *qc.residual_middle.shape), (True, True, True))
    residual = qc.residual_middle[np.ix_(rows, columns)]
    slice_number = order[qc.slice_index] + 1
    limit = float(np.percentile(np.abs(residual), 99.5)) or 1
    for axis, image, label, cmap, lower in zip(
        axes[0], (np.abs(residual), residual.real, residual.imag), ("Magnitude", "Real", "Imaginary"),
        ("magma", "RdBu_r", "RdBu_r"), (0, -limit, -limit), strict=True,
    ):
        rendered = axis.imshow(image, cmap=cmap, vmin=lower, vmax=limit, origin="lower")
        axis.set(title=f"{label} residual · Raw slice {slice_number}", xticks=[], yticks=[])
        figure.colorbar(rendered, ax=axis, shrink=0.8)

    for axis, values, title, ylabel in zip(
        axes[1], (qc.correlation, qc.moran_i, qc.rms),
        ("Output vs residual", "Residual magnitude", "Complex residual"),
        ("Mean |Pearson r|", "Moran I", "RMS (noise units)"), strict=True,
    ):
        axis.plot(np.arange(1, len(order) + 1), np.asarray(values, dtype=float)[order])
        axis.set(title=title, xlabel="Raw slice", ylabel=ylabel)
        axis.grid(alpha=0.25)
    metrics = ["Residual = model input − model output"]
    if qc.relative_l2 is not None:
        metrics.append(f"Relative L2 {qc.relative_l2:.2%}")
    else:
        metrics.append("Relative L2 unavailable")
    if qc.run_id is not None:
        metrics.append(f"Tyger run {qc.run_id}")
    if qc.inference_seconds is not None:
        metrics.append(f"Inference {qc.inference_seconds:.1f} s")
    return "\n".join((" · ".join(metrics), *qc.warnings))


def _redeem_normalization_figure(figure, qc):
    background = qc.redeem_background
    if background is None:
        noise, profile = figure.subplots(1, 2)
    else:
        grid = figure.add_gridspec(6, 2)
        noise = figure.add_subplot(grid[:3, 0])
        profile = figure.add_subplot(grid[3:, 0])
        for row, name in enumerate(("real", "imaginary", "magnitude")):
            axis = figure.add_subplot(grid[2 * row:2 * row + 2, 1])
            component = background["histograms"][name]
            counts, edges = component["counts"], component["edges"]
            axis.stairs(counts, edges, color="#16746c", label="Background")
            expected = component["expected_unit_noise_counts"]
            if expected is not None:
                axis.plot(
                    (np.asarray(edges[:-1]) + edges[1:]) / 2, expected,
                    color="tab:orange", label="Unit-noise reference",
                )
                if row == 0:
                    axis.legend()
            axis.set(
                title=f"{name.capitalize()} · mean {component['mean']:.3g} · SD {component['sd']:.3g}",
                ylabel="Count",
            )
            if row == 2:
                axis.set_xlabel("Normalized intensity")

    # REDEEM fits noise in centered inverse-FFT order. The Raw viewer uses
    # the forward FFT, independently of the signed acquisition lattice.
    readout_order = centered_fft_reflection_indices(qc.relative_profile.size)
    readout_label = "Readout bin (Raw image order)"
    noise.plot(qc.mean_magnitude[readout_order], label="Measured mean")
    noise.plot(qc.fitted_mean_magnitude[readout_order], label="Applied fit")
    noise.set(title="Noise readout profile", xlabel=readout_label, ylabel="Magnitude (ADC units)")
    noise.legend()
    profile.plot(qc.relative_profile[readout_order])
    profile.axhline(1, color="0.6", linestyle=":")
    profile.set(title="Relative noise profile q(x)", xlabel=readout_label, ylabel="Amplitude factor")

    metrics = [f"{qc.noise_count} noise readouts", f"{qc.measured_fraction:.1%} Cartesian support",
               f"Image component noise scale {qc.sigma_image:.4g}"]
    if background is None:
        metrics.append("Background region unavailable")
    return "\n".join((" · ".join(metrics), *qc.warnings))


def _display_indices(shape, reflections):
    if reflections is None:
        return tuple(np.arange(length) for length in shape)
    return tuple(
        centered_fft_reflection_indices(length) if reflect else np.arange(length)
        for length, reflect in zip(shape, reflections, strict=True)
    )


def _roi_ranges(order, start, stop):
    """Return contiguous display intervals for the exact recorded pixels."""
    inside = (start <= order) & (order < stop)
    boundaries = np.flatnonzero(np.diff(inside, prepend=False, append=False))
    return boundaries.reshape(-1, 2)


def _recorded_background_roi(report):
    """Return a stored ROI only when it fits the volume used by the report."""
    background = report.normalization.redeem_background
    roi = background.get("roi") if isinstance(background, dict) else None
    if not isinstance(roi, dict):
        return None
    index, bounds = roi.get("slice_index"), roi.get("xyxy")
    if (type(index) is not int or not isinstance(bounds, (list, tuple)) or len(bounds) != 4
            or any(type(value) is not int for value in bounds)):
        return None
    depth = report.denoising.rms.size
    height, width = report.denoising.residual_middle.shape
    x0, y0, x1, y1 = bounds
    if 0 <= index < depth and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height:
        return index, (x0, y0, x1, y1)
    return None


def _background_roi_figure(figure, report):
    roi = _recorded_background_roi(report)
    if roi is None:
        return "Background ROI unavailable for this volume."

    index, (x0, y0, x1, y1) = roi
    background = report.normalization.redeem_background
    magnitude = report.normalization.background_roi_magnitude
    shape = report.denoising.residual_middle.shape
    depth = report.denoising.rms.size
    height, width = shape
    reflections = report.display_reflections_zyx
    slices, rows, columns = _display_indices((depth, height, width), reflections)
    x_ranges, y_ranges = _roi_ranges(columns, x0, x1), _roi_ranges(rows, y0, y1)
    convention = "Raw" if reflections is not None else "REDEEM"
    axis = figure.subplots()
    if (isinstance(magnitude, np.ndarray) and magnitude.shape == shape and magnitude.dtype.kind in "fiu"
            and np.all(np.isfinite(magnitude)) and np.all(magnitude >= 0)):
        axis.imshow(magnitude[np.ix_(rows, columns)], cmap="gray", origin="lower", interpolation="nearest")
        title = "Raw magnitude"
        missing = None
    else:
        title = "Recorded background region"
        axis.grid(alpha=0.25)
        missing = "Raw slice unavailable in this QC report."
    for bottom, top in y_ranges:
        for left, right in x_ranges:
            axis.add_patch(Rectangle(
                (left - 0.5, bottom - 0.5), right - left, top - bottom,
                fill=False, edgecolor="tab:orange", linewidth=2,
            ))
    axis.set(
        title=f"{title} · {convention} slice {slices[index] + 1} of {depth}",
        xlabel="Readout index (x)", ylabel="Phase-encode index (y)",
        xlim=(-0.5, width - 0.5), ylim=(-0.5, height - 0.5), aspect="equal",
    )

    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))

    def describe_ranges(ranges):
        return ", ".join(str(start) if stop - start == 1 else f"{start}–{stop - 1}" for start, stop in ranges)

    details = [f"x {describe_ranges(x_ranges)}", f"y {describe_ranges(y_ranges)}"]
    if background["roi"].get("origin") == "automatic_candidate":
        details.append("Automatic background candidate")
    if background.get("scope") == "whole_volume":
        details.append(f"Same region pooled across all {depth} slices")
    voxels = background.get("n_voxels")
    if type(voxels) is int and voxels > 0:
        details.append(f"{voxels:,} voxels")
    return "\n".join(line for line in (" · ".join(details), missing) if line)


_REDEEM_CORRELATION_SERIES = (
    ("correlation", "Combined"), ("real_correlation", "Real"), ("imaginary_correlation", "Imaginary"),
)


def _redeem_denoising_figure(figure, qc, reflections=None):
    grid = figure.add_gridspec(3, 2, height_ratios=(1, 1, 0.9))
    image = figure.add_subplot(grid[:2, 0])
    correlation = figure.add_subplot(grid[0, 1])
    moran = figure.add_subplot(grid[1, 1], sharex=correlation)
    table = figure.add_subplot(grid[2, :])
    order, rows, columns = _display_indices((qc.rms.size, *qc.residual_middle.shape), reflections)
    slice_number = order[qc.slice_index] + 1
    convention = "Raw" if reflections is not None else "REDEEM"
    residual = qc.residual_middle[np.ix_(rows, columns)]
    rendered = image.imshow(np.abs(residual), cmap="magma", origin="lower")
    image.set(title=f"Residual magnitude · {convention} slice {slice_number}", xticks=[], yticks=[])
    figure.colorbar(rendered, ax=image, shrink=0.8)

    metrics = qc.redeem_measures["full"]
    slices = np.arange(1, len(order) + 1)
    for name, label in _REDEEM_CORRELATION_SERIES:
        correlation.plot(slices, np.asarray(metrics[name]["per_slice"], dtype=float)[order], label=label)
    correlation.set(title="Output–residual correlation", ylabel="Absolute Pearson r")
    correlation.legend()
    moran.plot(slices, np.asarray(metrics["moran_i"]["per_slice"], dtype=float)[order])
    moran.set(title="Moran’s I · magnitude residual", xlabel=f"{convention} slice", ylabel="Moran’s I")
    for axis in (correlation, moran):
        axis.axvline(slice_number, color="0.5", linestyle=":")
        axis.grid(alpha=0.25)

    rows = []
    for name, label in (*_REDEEM_CORRELATION_SERIES, ("moran_i", "Moran’s I")):
        row = metrics[name]
        values = (row["per_slice"][qc.slice_index], row["mean"], row["sd"])
        formatted = ["—" if value is None else f"{value:.3g}" for value in values]
        rows.append((label, *formatted, f"{row['valid_slices']}/{row['total_slices']}"))
    table.set_axis_off()
    table.table(
        cellText=rows, colLabels=("Metric", "Slice", "Mean", "SD", "Valid slices"),
        cellLoc="center", loc="center",
    )

    details = ["Residual = model input − model output"]
    if qc.run_id is not None:
        details.append(f"Tyger run {qc.run_id}")
    if qc.inference_seconds is not None:
        details.append(f"Inference {qc.inference_seconds:.1f} s")
    return "\n".join((" · ".join(details), *qc.warnings))
