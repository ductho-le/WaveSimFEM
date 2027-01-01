"""Shared publication figure styling, LaTeX text escaping, and atomic saving.

Used uniformly across :mod:`wavesimfem.analysis`, :mod:`wavesimfem.wave_reports`,
:mod:`wavesimfem.lamb`, :mod:`wavesimfem.characterisation`, and
:mod:`wavesimfem.characterisation_plots` so every exported figure adheres to
the 190 mm canvas width and 10 pt serif typography with zero global rcParams leaks.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from threading import RLock
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from wavesimfem.reporting import log
from wavesimfem.storage import atomic_output
from wavesimfem.units import Unit

# Figures are built with the object-oriented API (``Figure`` + its own canvas),
# so no pyplot state or global backend selection is involved. Matplotlib's
# rcParams and rendering internals are global: serialize plotting paths.
PLOT_LOCK = RLock()

FIGURE_FORMATS = ("png", "pdf", "svg", "eps")
FIGURE_WIDTH_MM = 190.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
FONT_SIZE_PT = 10.0

BASE_RC: dict[str, object] = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlepad": 4,
    "axes.labelpad": 3,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.edgecolor": "#7C8794",
    "axes.linewidth": 0.7,
    "axes.labelcolor": "#233044",
    "text.color": "#233044",
    "xtick.color": "#536273",
    "ytick.color": "#536273",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "legend.fontsize": 10,
    "legend.title_fontsize": 10,
    "legend.borderpad": 0.3,
    "legend.labelspacing": 0.3,
    "legend.handlelength": 1.5,
    "legend.columnspacing": 0.8,
    "legend.frameon": False,
    "grid.color": "#E3E8ED",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "image.interpolation": "nearest",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
    "savefig.bbox": None,
    "savefig.pad_inches": 0,
}

TRACE_COLORS = ("#167D9A", "#D97732", "#7356A6")

__all__ = [
    "BASE_RC",
    "FIGURE_FORMATS",
    "FIGURE_WIDTH_IN",
    "FIGURE_WIDTH_MM",
    "FONT_SIZE_PT",
    "PLOT_LOCK",
    "TRACE_COLORS",
    "axis_label",
    "format_title",
    "latex_text",
    "make_figure",
    "rc_style",
    "robust_limit",
    "save_figure",
    "style_line_axes",
    "typography_note",
]


def make_figure(height_mm: float, **kwargs: Any) -> Figure:
    """Build a publication canvas at its final physical size, before layout."""
    return Figure(figsize=(FIGURE_WIDTH_IN, height_mm / 25.4), **kwargs)


def typography_note(usetex: bool) -> str:
    """Accurate prose description matching the resolved Matplotlib text mode."""
    return "10 pt external LaTeX" if usetex else "10 pt built-in serif/mathtext"


def style_line_axes(ax: Axes) -> None:
    """Quiet reference grid for quantitative line charts (not heatmaps)."""
    ax.grid(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=0.02)


def robust_limit(values: np.ndarray) -> float:
    """A shared signed colour limit, with an explicit nonzero empty-data fallback."""
    arr = np.abs(np.asarray(values, dtype=float))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    peak = float(finite.max())
    return max(float(np.percentile(finite, 99)), 0.05 * peak) if peak > 0.0 else 1.0


def rc_style(usetex: bool = False) -> dict[Any, Any]:
    """Return scoped Matplotlib rcParams for external LaTeX or built-in serif mode."""
    return {
        **BASE_RC,
        "text.usetex": usetex,
        "font.serif": ["Computer Modern Roman"] if usetex else ["DejaVu Serif"],
    }


def format_title(text: str, usetex: bool) -> str:
    """Bold title text in both rendering modes."""
    return rf"\textbf{{{text}}}" if usetex else text


def latex_text(text: str) -> str:
    """Escape literal labels while preserving intentional math and TeX commands."""
    pieces = re.split(r"(?<!\\)\$", text)
    for i, piece in enumerate(pieces):
        piece = re.sub(r"(?<!\\)([%&#])", r"\\\1", piece)
        if i % 2 == 0:
            piece = re.sub(r"(?<!\\)_", r"\_", piece)
        pieces[i] = piece
    text = "$".join(pieces)
    substitutions = {
        "μ": r"\ensuremath{\mu}",
        "µ": r"\ensuremath{\mu}",
        "²": r"\ensuremath{^{2}}",
        "³": r"\ensuremath{^{3}}",
        "≥": r"\ensuremath{\geq}",
        "≤": r"\ensuremath{\leq}",
        "Δ": r"\ensuremath{\Delta}",
        "λ": r"\ensuremath{\lambda}",
        "α": r"\ensuremath{\alpha}",
        "β": r"\ensuremath{\beta}",
        "θ": r"\ensuremath{\theta}",
        "π": r"\ensuremath{\pi}",
        "−": "-",
        "×": r"\ensuremath{\times}",
        "°": r"\ensuremath{^{\circ}}",
        "≈": r"\ensuremath{\approx}",
        "–": "--",
        "—": "---",
        "·": r"\ensuremath{\cdot}",
        "₀": r"\ensuremath{_{0}}",
        "→": r"\ensuremath{\rightarrow}",
    }
    for char, replacement in substitutions.items():
        text = text.replace(char, replacement)
    return text


def axis_label(quantity: str, unit: Unit) -> str:
    """Format an axis label as ``Quantity [unit]``."""
    return f"{quantity} [{unit.tex}]"


def save_figure(fig: Figure, base: str, formats: Sequence[str], dpi: int) -> list[str]:
    """Finalize typography/size and atomically export ``fig`` in all requested formats."""
    from wavesimfem.analysis import resolve_usetex

    formats = tuple(ext.lower().lstrip(".") for ext in formats)
    if not formats:
        raise ValueError("At least one figure format is required")
    for ext in formats:
        if ext not in FIGURE_FORMATS:
            raise ValueError(f"Unsupported figure format '{ext}'")
    with PLOT_LOCK:
        # Preserve the figure's rendering mode even outside its creation context.
        text = next(iter(fig.findobj(match=Text)), None)
        tex = resolve_usetex(text.get_usetex() if text is not None else False)
        fig.set_size_inches(FIGURE_WIDTH_IN, fig.get_figheight(), forward=False)
        # Tick labels can be created lazily. Set their defaults as well as all
        # existing Text objects, including legends and colorbar offset numbers.
        for ax in fig.axes:
            ax.tick_params(axis="both", which="both", labelsize=FONT_SIZE_PT)
            ax.get_xticklabels()
            ax.get_yticklabels()
            title = ax.get_title()
            if tex and title and not title.startswith(r"\textbf{"):
                ax.set_title(format_title(title, True))
        for artist in fig.findobj(match=Text):
            artist.set_fontsize(FONT_SIZE_PT)
            artist.set_fontfamily("serif")
            artist.set_usetex(tex)
            if tex:
                artist.set_text(latex_text(artist.get_text()))
        paths = []
        ps_logger = logging.getLogger("matplotlib.backends.backend_ps")
        for ext in formats:
            path = f"{base}.{ext}"
            # EPS has no alpha channel; translucent legend frames/grid lines are
            # flattened to opaque by design, so the backend's warning is suppressed.
            previous = ps_logger.level
            if ext == "eps":
                ps_logger.setLevel(logging.ERROR)
            try:
                with (
                    matplotlib.rc_context(rc_style(tex)),
                    atomic_output(path, binary=True) as stream,
                ):
                    fig.savefig(stream, format=ext, dpi=dpi, bbox_inches=None)
            finally:
                ps_logger.setLevel(previous)
            log(f"  Saved: {path}")
            paths.append(path)
    return paths
