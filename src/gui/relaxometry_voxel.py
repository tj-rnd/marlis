"""Read-only inspection of a voxel's displayed quantitative map fit."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout
import pyqtgraph as pg


@dataclass(frozen=True)
class VoxelFit:
    sequence_name: str
    times_ms: NDArray
    samples_mv: NDArray
    eligible: NDArray[np.bool_]
    used: NDArray[np.bool_]
    curve: tuple[NDArray, NDArray] | None
    quadrature_mv: NDArray | None
    cutoff_mv: float | None
    estimate_ms: float | None
    detail: str


@dataclass(frozen=True)
class VoxelFitSeries:
    """Source images and threshold for the selected map stage and version."""

    sequence_name: str
    times_s: tuple[float, ...]
    images: tuple[NDArray, ...]
    threshold_value: float
    noise_sigma_mv: float | None = None

    def __post_init__(self):
        if self.sequence_name not in ("t1_map", "t2_map"):
            raise ValueError("The voxel inspector requires a T1 or T2 map.")
        times = np.asarray(self.times_s)
        if (times.ndim != 1 or len(times) != len(self.images) or len(times) < 3
                or not np.all(np.isfinite(times) & (times > 0))
                or len(np.unique(times)) != len(times)):
            raise ValueError("The voxel inspector requires a complete series of source images and times.")
        if self.sequence_name == "t2_map" and not np.all(np.diff(times) > 0):
            raise ValueError("The voxel inspector requires increasing echo times.")
        if not np.isfinite(self.threshold_value) or self.threshold_value < 0:
            raise ValueError("The voxel inspector requires a finite, nonnegative threshold.")
        if self.noise_sigma_mv is not None and (not np.isfinite(self.noise_sigma_mv) or self.noise_sigma_mv < 0):
            raise ValueError("The voxel inspector requires a finite, nonnegative noise estimate.")

    @cached_property
    def _reference_index(self) -> int:
        return int(np.argmax(self.times_s)) if self.sequence_name == "t1_map" else 0

    @cached_property
    def _sample_dtype(self):
        dtype = np.result_type(*(image.dtype for image in self.images))
        return np.result_type(dtype, np.float32) if self.sequence_name == "t2_map" else dtype

    @cached_property
    def _threshold_mv(self) -> float | np.floating:
        if self.sequence_name == "t2_map" and self.noise_sigma_mv is not None:
            return self.threshold_value * self.noise_sigma_mv
        reference = np.abs(self.images[self._reference_index].astype(self._sample_dtype, copy=False))
        finite = np.isfinite(reference)
        if self.sequence_name == "t2_map":
            # The first-echo peak is measured over voxels with a complete finite train.
            for image in self.images[1:]:
                finite &= np.isfinite(np.abs(image.astype(self._sample_dtype, copy=False)))
        return self.threshold_value / 100 * np.max(reference, where=finite, initial=0.0)

    def inspect(self, index: tuple[int, int, int], estimate_s: float | None) -> VoxelFit:
        """Recover the displayed curve without updating its fitted time constant."""
        times = np.asarray(self.times_s, dtype=float)
        samples = np.asarray([image[index] for image in self.images], dtype=self._sample_dtype)
        if self.sequence_name == "t1_map":
            return self._inspect_t1(times, samples, estimate_s)
        return self._inspect_t2(times, samples, estimate_s)

    def _inspect_t1(self, times, samples, estimate_s):
        magnitudes = np.abs(samples)
        anchor = magnitudes[self._reference_index]
        if np.isfinite(anchor) and anchor > 0:
            phase = np.conj(samples[self._reference_index] / anchor)
            rotated = np.where(np.isfinite(samples), samples, np.nan) * phase
            signal, quadrature = rotated.real, rotated.imag
        else:
            signal, quadrature = magnitudes, None

        eligible = np.zeros(len(times), dtype=bool)
        curve = None
        if not np.all(np.isfinite(samples)):
            detail = "At least one inversion-recovery sample is nonfinite."
        elif quadrature is None or not (magnitudes > self._threshold_mv)[self._reference_index]:
            detail = f"The longest-TI reference does not exceed the {self._threshold_mv:.4g} mV cutoff."
        else:
            scaled = (samples / magnitudes.max()) * phase
            if np.ptp(scaled.real) <= 1e-6:
                detail = "The signed recovery is too flat to estimate T₁."
            elif np.sum(scaled.imag ** 2) > np.sum(scaled.real ** 2):
                detail = "Quadrature energy exceeds signed signal energy."
            else:
                eligible[:] = True
                detail = "All inversion times are eligible."
                if _positive_estimate(estimate_s):
                    curve = _recovery_curve(times, signal, estimate_s)
                if curve is None:
                    detail = "The selected map has no recoverable T₁ curve for this voxel."

        return self._inspection(times, signal, eligible, curve, quadrature, None, estimate_s, detail)

    def _inspect_t2(self, times, samples, estimate_s):
        magnitudes = np.abs(samples)
        signal = magnitudes.astype(float)
        threshold = self._threshold_mv
        eligible = np.zeros(len(times), dtype=bool)
        curve = None
        if not np.all(np.isfinite(signal)):
            detail = "At least one echo magnitude is nonfinite."
        elif not (magnitudes > threshold)[0]:
            detail = f"The first echo does not exceed the {threshold:.4g} mV cutoff."
        else:
            eligible[:] = np.logical_and.accumulate(signal >= threshold) if self.noise_sigma_mv else True
            count = int(eligible.sum())
            stop = (f"Echo {count + 1} (TE {times[count] * 1000:.5g} ms) falls below the cutoff. "
                    if count < len(times) else "")
            if count < 3:
                detail = f"{stop}Only {count} consecutive echoes are eligible. The fit requires at least three."
            elif not _positive_estimate(estimate_s):
                detail = f"{stop}The selected map has no finite T₂ estimate for this voxel."
            else:
                curve = _decay_curve(times[eligible], signal[eligible], estimate_s)
                detail = f"{stop}The following echoes are also excluded." if stop else "All echoes are eligible."

        cutoff = threshold if self.noise_sigma_mv is not None else None
        return self._inspection(times, signal, eligible, curve, None, cutoff, estimate_s, detail)

    def _inspection(self, times, signal, eligible, curve, quadrature, cutoff, estimate_s, detail):
        return VoxelFit(
            self.sequence_name, times * 1000, signal, eligible, eligible & (curve is not None),
            curve, quadrature, cutoff, estimate_s * 1000 if _positive_estimate(estimate_s) else None, detail,
        )


@dataclass(frozen=True)
class AdcVoxelFit:
    b_values: NDArray
    samples_mv: NDArray
    used: NDArray[np.bool_]
    curve: tuple[NDArray, NDArray] | None
    estimate_mm2_per_s: float | None
    detail: str


@dataclass(frozen=True)
class AdcVoxelSeries:
    """Diffusion-weighted source images in acquisition order."""

    b_values: tuple[float, ...]
    images: tuple[NDArray, ...]

    def __post_init__(self):
        b = np.asarray(self.b_values, dtype=float)
        if (b.ndim != 1 or len(b) != len(self.images) or len(b) < 2
                or not np.all(np.isfinite(b)) or len(np.unique(b)) != len(b)):
            raise ValueError("The ADC inspector requires a complete series of source images and distinct b-values.")

    def inspect(self, index: tuple[int, int, int], estimate_mm2_per_s: float | None) -> AdcVoxelFit:
        b = np.asarray(self.b_values, dtype=float)
        order = np.argsort(b)
        b = b[order]
        signal = np.abs(np.asarray([image[index] for image in self.images]))[order]
        estimate = estimate_mm2_per_s
        if estimate is not None and not np.isfinite(estimate):
            estimate = None

        used = np.zeros(len(b), dtype=bool)
        curve = None
        if not np.all(np.isfinite(signal) & (signal > 0)):
            detail = "The ADC fit requires a finite, positive magnitude at every b-value."
        elif estimate is None:
            detail = "The selected map has no ADC estimate for this voxel."
        else:
            used[:] = True
            grid = np.linspace(b[0], b[-1], 200)
            # At the displayed slope, the least-squares intercept is the mean
            # log signal evaluated at the mean b-value.
            centered_log_signal = np.log(signal).mean(dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                fitted = np.exp(centered_log_signal - estimate * (grid - b.mean()))
            if np.all(np.isfinite(fitted)):
                curve = grid, fitted
                detail = "All b-values were used in the log-linear fit."
            else:
                detail = "The fitted magnitude cannot be displayed for this voxel."
        return AdcVoxelFit(b, signal, used, curve, estimate, detail)


def _positive_estimate(estimate_s: float | None) -> bool:
    return estimate_s is not None and np.isfinite(estimate_s) and estimate_s > 0


def _recovery_curve(times, signal, estimate_s):
    start = times.min()
    grid = np.linspace(start, times.max(), 200)
    # Centering the decay gives the same linear amplitude as the archived T1 fit.
    decay = np.exp(-(times - start) / estimate_s)
    design = decay.mean() - decay
    power = np.dot(design, design)
    if power == 0:
        return None
    amplitude = np.dot(design, signal - signal.mean()) / power
    return grid * 1000, signal.mean() + amplitude * (decay.mean() - np.exp(-(grid - start) / estimate_s))


def _decay_curve(times, signal, estimate_s):
    start = times[0]
    grid = np.linspace(start, times[-1], 200)
    decay = np.exp(-(times - start) / estimate_s)
    amplitude = np.dot(signal, decay) / np.dot(decay, decay)
    return grid * 1000, amplitude * np.exp(-(grid - start) / estimate_s)


class RelaxometryVoxelDialog(QDialog):
    """Modeless plot for inspecting successive voxels in History."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.resize(660, 440)
        self.summary = QLabel()
        self.summary.setObjectName("relaxometryVoxelSummary")
        self.detail = QLabel()
        self.detail.setObjectName("relaxometryVoxelDetail")
        for label in (self.summary, self.detail):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.plot = pg.PlotWidget(background="w")
        self.plot.setObjectName("relaxometryVoxelPlot")
        self.plot.showGrid(x=True, y=True, alpha=.12)
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.enableAutoSIPrefix(False)
            axis.setPen("#405a72")
            axis.setTextPen("#293340")
        self.plot.addLegend(offset=(-10, 8), labelTextColor="#293340", brush=pg.mkBrush(255, 255, 255, 230))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.detail)
        layout.addWidget(buttons)

    def show_voxel(self, inspection: VoxelFit, *, position: str, stage: str):
        is_t1 = inspection.sequence_name == "t1_map"
        quantity = "T₁" if is_t1 else "T₂"
        estimate = "No estimate" if inspection.estimate_ms is None else f"{quantity} {inspection.estimate_ms:.5g} ms"
        self._describe(quantity, position, stage, estimate, inspection.used, inspection.detail)
        self.plot.setLabel("bottom", "Inversion time" if is_t1 else "Echo time", units="ms")
        self.plot.setLabel("left", "Signal" if inspection.quadrature_mv is not None else "Magnitude", units="mV")
        times = inspection.times_ms
        self._draw_samples(times, inspection.samples_mv, inspection.curve, inspection.used, inspection.eligible,
                           excluded_label="Excluded samples" if is_t1 else "Excluded echoes")
        if inspection.quadrature_mv is not None:
            self.plot.plot(times, inspection.quadrature_mv, name="Quadrature", pen=None,
                           symbol="+", symbolPen="#697a8c", symbolBrush="#697a8c", symbolSize=7)
        if inspection.cutoff_mv is not None:
            self.plot.plot((times.min(), times.max()), (inspection.cutoff_mv, inspection.cutoff_mv),
                           name="Noise cutoff", pen=pg.mkPen("#697a8c", style=Qt.PenStyle.DashLine))
        # Keep the legend away from the rising branch or a late rebound.
        self._present(align=0 if is_t1 or inspection.curve is None else 1)

    def show_adc(self, inspection: AdcVoxelFit, *, position: str, stage: str):
        adc = inspection.estimate_mm2_per_s
        estimate = "No estimate" if adc is None else f"ADC {adc * 1000:.5g} × 10⁻³ mm²/s"
        self._describe("ADC", position, stage, estimate, inspection.used, inspection.detail)
        self.plot.setLabel("bottom", "b-value", units="s/mm²")
        self.plot.setLabel("left", "Magnitude", units="mV")
        self._draw_samples(inspection.b_values, inspection.samples_mv, inspection.curve, inspection.used,
                           inspection.used, excluded_label="Excluded samples")
        self._present(align=0 if adc is not None and adc < 0 else 1)

    def _describe(self, quantity, position, stage, estimate, used, detail):
        self.setWindowTitle(f"{quantity} voxel fit")
        self.summary.setText(f"{position}  ·  {stage}  ·  {estimate}  ·  {used.sum()}/{len(used)} used")
        self.detail.setText(detail)
        self.plot.clear()

    def _draw_samples(self, x, signal, curve, used, eligible, *, excluded_label):
        if curve is not None:
            self.plot.plot(*curve, name="Fit at map value", pen=pg.mkPen("#08796d", width=2))
        for mask, label, symbol, color in (
            (used, "Used in fit", "o", "#174e89"),
            (eligible & ~used, "Eligible, no fit", "d", "#685493"),
            (~eligible, excluded_label, "x", "#a34a24"),
        ):
            valid = mask & np.isfinite(signal)
            if np.any(valid):
                self.plot.plot(x[valid], signal[valid], name=label, pen=None,
                               symbol=symbol, symbolPen=color, symbolBrush=color, symbolSize=8)

    def _present(self, *, align):
        self.plot.getPlotItem().legend.anchor((align, 0), (align, 0), offset=(10 if align == 0 else -10, 8))
        self.plot.enableAutoRange()
        self.show()
        self.raise_()
        self.activateWindow()
