"""Build the same shimming progress views for live trials and MRD replay."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from sequences.fid.fid import _spectral_fwhm

from .workflows import Curve, CurveMarker, ResultView, _view


@dataclass(frozen=True)
class ShimTrial:
    role: str
    offsets: tuple[float, float, float]
    peak: float
    width: float


def shim_trial_view(signal, dwell, *, echo, role, offsets, peak, peak_width):
    width = signal.fwhm_hz
    if peak_width:
        band = np.abs(signal.frequency_hz) <= peak_width / 2
        width = _spectral_fwhm(signal.frequency_hz[band], signal.spectrum[band])
    linewidth = f"{width:.5g} Hz" if isfinite(width) else "Unavailable"
    xyz = ", ".join(f"{value:.5g}" for value in offsets)
    peak_label, peak_unit = ("Echo peak", "mV") if echo else ("Spectral peak", "mV·s")
    view = replace(_view(signal, dwell, echo=echo),
                   detail=f"Linewidth (FWHM): {linewidth}\nXYZ offsets: {xyz} mT/m\n{peak_label}: {peak:.5g} {peak_unit}")
    return ShimTrial(role, offsets, peak, width), view


def shim_overviews(trials, *, echo, validated_offsets=None):
    """Show the best tested setting and its separate validation measurement."""
    eligible = [i for i, trial in enumerate(trials) if trial.role not in ("dummy", "validation")]
    matching = [i for i in eligible if trials[i].offsets == validated_offsets]
    best = max(matching or eligible, key=lambda i: trials[i].peak, default=None)
    validation = next((i for i, trial in enumerate(trials) if trial.role == "validation"), None)
    detail = ""
    if best is not None:
        xyz = " · ".join(f"{axis} {value:+.5g}" for axis, value in zip("XYZ", trials[best].offsets))
        detail = f"Best shims · Trial {best + 1} · {xyz} mT/m"
    x = np.arange(1, len(trials) + 1)

    def curve(title, axis_label, values):
        markers = []
        for index, label, symbol, color, size in (
            (validation, "Validation", "d", "#a1490b", 12),
            (best, "Best peak", "star", "#08734b", 19),
        ):
            if index is not None and isfinite(values[index]):
                markers.append(CurveMarker(label, index + 1, values[index], symbol, color, size))
        return Curve(title, "Trial", axis_label, x, values, point_name="Measured", markers=tuple(markers))

    peak = curve("Shimming progress", "Echo peak (mV)" if echo else "Spectral peak (mV·s)",
                 np.array([trial.peak for trial in trials]))
    width = curve("Spectral linewidth by trial", "FWHM (Hz)",
                  np.array([trial.width for trial in trials]))
    return (ResultView((peak,), detail),
            ResultView((width,), "\n".join(filter(None, (detail, "Linewidth shown for resolved peaks.")))))
