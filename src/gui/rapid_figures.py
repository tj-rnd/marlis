"""Render RAPID diagnostic figures off the Qt event loop."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from sequences.dwi.rapid import UNIFORM_DISPERSION, direction_label

from .profile_view import format_scanner_parameter
from .workflows import ResultView


RELATIVE_CORRECTION_TITLE = "Relative gradient correction"


def _figure(title, width=10, height=5):
    figure = Figure(figsize=(width, height), dpi=130, layout="constrained")
    figure.suptitle(title, weight="bold")
    return figure


def _view(title, figure, detail):
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return title, ResultView((), detail, figure=np.asarray(canvas.buffer_rgba()).copy())


def rapid_figures(result, fov_m, axes, *, correction, candidate_scales=None):
    """Return the routine figures and the exploratory correction figure."""
    roi = result.mask
    positions = np.argwhere(roi)
    spacing = 1000 * np.asarray(fov_m[::-1]) / roi.shape
    center = positions[np.argmin(np.sum(((positions - positions.mean(axis=0)) * spacing)**2, axis=1))]
    coords = [(np.arange(n) - (n - 1)/2) * step for n, step in zip(roi.shape, spacing)]
    return (
        _signal_decay(result, coords, center, axes[::-1]),
        _linearity(result),
        _uniformity(result, coords, center, axes[::-1]),
        _axis_agreement(result),
        _relative_correction(result, correction, candidate_scales),
    )


def _signal_decay(result, coords, center, axes):
    title = "Directional signal decay"
    fig = _figure(f"RAPID · {title}")
    grid = fig.add_gridspec(3, 2, width_ratios=(1, 3))
    for axis, index in enumerate(center):
        panel = fig.add_subplot(grid[axis, 0])
        row, col = [i for i in range(3) if i != axis]
        x, y = coords[col], coords[row]
        panel.imshow(np.take(result.reference, index, axis=axis), cmap="gray", origin="lower",
                     extent=(x[0], x[-1], y[0], y[-1]))
        panel.contour(x, y, np.take(result.mask, index, axis=axis), levels=[.5], colors=["cyan"])
        panel.set(xlabel=f"{axes[col].upper()} (mm)", ylabel=f"{axes[row].upper()} (mm)")
    chart = fig.add_subplot(grid[:, 1])
    chart.plot(result.reference_b, 100, "o", color="gray", label="Mean reference")
    for i, (b, signal) in enumerate(zip(result.b, result.relative_signal), 1):
        line, = chart.plot(b, signal, "o", markersize=3, label=direction_label(i))
        chart.plot(b, np.exp(np.polyval(np.polyfit(b, np.log(signal), 1), b)), color=line.get_color())
    chart.set(xlabel="Nominal central-line b (s/mm²)", ylabel="Mean signal (% of mean reference)")
    chart.legend(fontsize=7, ncols=2)
    return _view(title, fig, "Mean reference and shared interior mask")


def _linearity(result):
    title = "A · Gradient amplitude linearity"
    fig = _figure(f"RAPID {title}")
    residuals = result.residuals
    limit = max(float(np.max(np.abs(residuals))), 1e-10) * 1.06
    bins = np.linspace(-limit, limit, 32)
    means, spreads = residuals.mean(axis=1), 3 * residuals.std(axis=1)
    maximum = max(np.histogram(row, bins)[0].max() for row in residuals)
    limits = max(limit, float(np.max(np.abs(means) + spreads))) * 1.05
    flags = np.abs(means) > spreads
    charts = fig.subplots((len(flags)+2)//3, min(3, len(flags)), squeeze=False).ravel()
    for panel, b, row, mean, spread, flagged in zip(charts, result.b.mean(axis=0), residuals, means, spreads, flags):
        panel.hist(row, bins=bins, color="#28758f")
        panel.axvline(0, color="gray", linestyle="--")
        panel.errorbar(mean, -0.15 * maximum, xerr=spread, fmt="o", color="#a63b35", capsize=4)
        panel.set(xlim=(-limits, limits), ylim=(-0.32 * maximum, maximum * 1.1),
                  title=f"{b:.2f} s/mm²" + (" *" if flagged else ""),
                  xlabel="Fitted − measured log signal", ylabel="Voxel count")
    for panel in charts[len(flags):]:
        panel.set_axis_off()
    return _view(title, fig, f"{flags.sum()} of {len(flags)} b-values flagged · Mean ± 3 population SD")


def _uniformity(result, coords, center, axes):
    title = "B · Spatial uniformity"
    fig = _figure(f"RAPID {title}", width=12, height=4)
    md = result.mean_diffusivity
    overall = md[result.mask].mean()
    if abs(overall) <= np.finfo(float).eps:
        fig.text(.5, .5, "Relative MD is undefined for a zero mean.", ha="center")
        return _view(title, fig, "Mean MD is zero")
    relative = 100 * (md / overall - 1)
    panels = fig.subplots(1, 4, sharey=True)
    for panel, (sweep, fixed) in zip(panels, ((1, 0), (2, 0), (0, 2), (0, 1))):
        average = 3 - sweep - fixed
        section = np.moveaxis(relative, (fixed, average, sweep), (0, 1, 2))[center[fixed]]
        valid = np.isfinite(section).sum(axis=0) >= 2
        x = coords[sweep][valid]
        mean = np.nanmean(section[:, valid], axis=0)
        sd = np.nanstd(section[:, valid], axis=0, ddof=1)
        panel.axhline(0, color="gray", linestyle="--")
        panel.plot(x, mean, "o-", color="#a63b35")
        panel.fill_between(x, mean-sd, mean+sd, color="#a63b35", alpha=.2)
        plane = "".join(axis for axis in "XYZ" if axis.lower() != axes[fixed])
        panel.set(title=f"{plane} plane", xlabel=f"{axes[sweep].upper()} position (mm)")
        panel.margins(x=.05)
    panels[0].set_ylabel("MD relative to mean (%)")
    return _view(title, fig, "Dots: line means · 0%: shared-mask mean MD · Band: ±1 sample SD")


def _axis_agreement(result):
    title = "C · Gradient-axis agreement"
    fig = _figure(f"RAPID {title}")
    sphere = fig.add_subplot(121, projection="3d")
    _draw_sphere(sphere, result.principal_axes, result.dominant_axis)
    chart = fig.add_subplot(122)
    low, high = result.interval_deg
    observed = result.dispersion_deg
    flagged = not low <= UNIFORM_DISPERSION <= high
    chart.axvline(UNIFORM_DISPERSION, linestyle="--", color="#a63b35" if flagged else "gray",
                  label=f"Uniform: {UNIFORM_DISPERSION:.2f}°" + (" *" if flagged else ""))
    chart.hlines(0, low, high, color="#0c6386", linewidth=4, label="Bootstrap mean ± 3 SD")
    chart.scatter(observed, .25, color="#0c6386", label="Observed")
    chart.set(xlabel="Axis dispersion (°)", ylim=(-.28, .8), yticks=[])
    chart.legend(loc="upper left")
    return _view(title, fig, f"Observed {observed:.2f}° · Bootstrap interval {low:.2f}° to {high:.2f}°")


def _draw_sphere(sphere, vectors, dominant):
    theta, phi = np.meshgrid(np.linspace(0, 2*np.pi, 25), np.linspace(0, np.pi, 13))
    sphere.plot_wireframe(np.cos(theta)*np.sin(phi), np.sin(theta)*np.sin(phi), np.cos(phi),
                          color="#96aab1", linewidth=.5, alpha=.5)
    sphere.scatter(*np.concatenate((vectors, -vectors)).T, s=5, color="#0c6386", depthshade=False)
    line = dominant * 1.1
    sphere.plot(*np.array([-line, line]).T, color="#a63b35", linewidth=2)
    angle_x = np.degrees(np.arccos(np.clip(abs(dominant[0]), 0, 1)))
    sphere.set(xlabel="X", ylabel="Y", zlabel="Z",
               title=f"{len(vectors)} voxels · dominant axis to X: {angle_x:.2f}°")
    sphere.set_box_aspect((1, 1, 1))


def _relative_correction(result, correction, candidate_scales):
    title = RELATIVE_CORRECTION_TITLE
    fig = _figure(f"RAPID · {title}", width=12, height=5)
    for column, (label, axes, dominant, dispersion) in enumerate((
        ("Nominal", result.principal_axes, result.dominant_axis, result.dispersion_deg),
        ("Relative fit", correction.principal_axes, correction.dominant_axis, correction.dispersion_deg),
    )):
        panel = fig.add_subplot(1, 3, column + 1, projection="3d")
        _draw_sphere(panel, axes, dominant)
        panel.set_title(f"{label} · Dispersion {dispersion:.2f}°")
    table = fig.add_subplot(1, 3, 3)
    table.set_axis_off()
    table.set_title("Reference-axis scenarios")
    first_proposal_y, proposal_spacing = .92, .29
    if candidate_scales is not None:
        # Each scenario leaves its reference axis at the original scale.
        acquisition_scales = tuple(candidate_scales[i][i] for i in range(3))
        _, baseline, unit = format_scanner_parameter("gradient_full_scale_t_per_m", acquisition_scales)
        table.text(.02, .92, f"Current at acquisition · X / Y / Z ({unit})\n{baseline}",
                   transform=table.transAxes, va="top", weight="bold")
        first_proposal_y, proposal_spacing = .75, .245
    for i, (axis, row) in enumerate(zip("XYZ", correction.multipliers)):
        ratios = "   ".join(f"{value:.4f}" for value in row)
        label = f"Hold {axis} fixed · XYZ multipliers\n{ratios}"
        if candidate_scales is not None:
            name, candidate, unit = format_scanner_parameter("gradient_full_scale_t_per_m", tuple(candidate_scales[i]))
            label += f"\n{name} ({unit})\n{candidate}"
        table.text(.02, first_proposal_y - proposal_spacing * i, label, transform=table.transAxes, va="top")
    detail = "Exploratory fit · Relative scale scenarios"
    if not correction.converged:
        detail += " · Search reached its iteration limit"
    return _view(title, fig, detail)
