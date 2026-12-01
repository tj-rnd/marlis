"""Display normalization and denoising quality control beside Cartesian results."""

import numpy as np
from matplotlib.figure import Figure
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
        self._loaded = [-1, -1]
        self._selection = QComboBox()
        self._selection.setAccessibleName("SNRAware QC acquisition")
        self._selection.addItems([label for label, _ in reports])
        self._selection.setVisible(len(reports) > 1)
        self._tabs = QTabWidget()
        self._panels = []
        for label in ("Normalization", "Denoising"):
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
        if selected < 0 or self._loaded[tab] == selected:
            return
        _, report = self._reports[selected]
        label, canvas = self._panels[tab]
        canvas.figure.clear()
        if tab == 0:
            detail = _normalization_figure(canvas.figure, report.normalization)
        else:
            detail = _denoising_figure(canvas.figure, report.denoising)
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
    residual = qc.residual_middle
    slice_number = qc.slice_index + 1
    limit = float(np.percentile(np.abs(residual), 99.5)) or 1
    for axis, image, label, cmap, lower in zip(
        axes[0], (np.abs(residual), residual.real, residual.imag), ("Magnitude", "Real", "Imaginary"),
        ("magma", "RdBu_r", "RdBu_r"), (0, -limit, -limit), strict=True,
    ):
        rendered = axis.imshow(image, cmap=cmap, vmin=lower, vmax=limit, origin="lower")
        axis.set(title=f"{label} residual · slice {slice_number}", xticks=[], yticks=[])
        figure.colorbar(rendered, ax=axis, shrink=0.8)

    for axis, values, title, ylabel in zip(
        axes[1], (qc.correlation, qc.moran_i, qc.rms),
        ("Output vs residual", "Residual magnitude", "Complex residual"),
        ("Mean |Pearson r|", "Moran I", "RMS (noise units)"), strict=True,
    ):
        axis.plot(np.arange(1, len(values) + 1), np.asarray(values, dtype=float))
        axis.set(title=title, xlabel="Slice", ylabel=ylabel)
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
