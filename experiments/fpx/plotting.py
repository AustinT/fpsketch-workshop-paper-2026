"""Figure style shared by every figure: NeurIPS sizes (tueplots), LaTeX text
when available, and one fixed colour/marker/line style per method.

Colours are the first six slots of the dataviz reference categorical palette,
in its fixed order (validated for adjacent-pair colour-vision separation).
More than three series share a plot, so every method also has its own marker
and variants of a method share its hue with a different line style.
"""

from __future__ import annotations

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from tueplots import bundles  # noqa: E402

from . import config as cfg  # noqa: E402

USETEX = shutil.which("latex") is not None
_bundle = bundles.neurips2024(usetex=USETEX, rel_width=1.0)
if USETEX:
    _bundle["text.latex.preamble"] += r"\usepackage{amsmath}"
plt.rcParams.update(_bundle)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
                     "lines.markersize": 3.5, "legend.frameon": False})

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2 = "#191919", "#666666"

# key -> (label, colour, marker, linestyle)
STYLE: dict[str, tuple[str, str, str, str]] = {
    "exact": (r"Exact $T$", INK, "", "-"),
    "fpsketch": ("fpsketch", BLUE, "o", "-"),
    "fold_tmm": (r"Folding + $T$", ORANGE, "s", "-"),
    "fold_tdot": (r"Folding + $T_{\mathrm{dot}}$", ORANGE, "s", "--"),
    "sortslice_tmm": (r"Sort \& Slice + $T$" if USETEX else "Sort & Slice + $T$", AQUA, "D", "-"),
    "minhash": ("MinHash", YELLOW, "^", "-"),
    "icws": ("ICWS", YELLOW, "v", "--"),
    "trf": ("TRF", MAGENTA, "P", "-"),
    "sb": ("Folding + S--B" if USETEX else "Folding + S–B", GREEN, "X", "-"),
    "sb_noclip": ("Folding + S--B (no clip)" if USETEX else "Folding + S–B (no clip)", GREEN, "X", ":"),
    # appendix variants, raw features
    "fold_counts": ("Folded counts", ORANGE, "s", "-"),
    "sortslice_counts": ("Sort \\& Slice counts" if USETEX else "Sort & Slice counts", AQUA, "D", "-"),
}
# fpsketch with m blocks: one hue, light -> dark with m (sequential)
M_COLORS = {1: "#a9cdf5", 2: "#6aa8ec", 4: BLUE, 8: "#1a5ba6", 16: "#0e3463"}
FP_LABEL = {"ecfp4": "ECFP4", "giant": "Giant"}


def style(key: str) -> dict:
    label, color, marker, ls = STYLE[key]
    return {"label": label, "color": color, "marker": marker, "linestyle": ls}


TEXT_WIDTH = 5.5  # inches, NeurIPS


def fig(nrows: int = 1, ncols: int = 1, height: float = 2.0, width: float = TEXT_WIDTH, **kw):
    """Figure at the full text width; `height` in inches per row."""
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(width, height * nrows), squeeze=False, **kw)


def d_axis(ax, d_values=cfg.D_VALUES, label: str = "$d$", every: int = 1) -> None:
    """log2 d axis; `every` = 2 labels every other tick (for narrow panels)."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(d_values))
    ax.set_xticklabels([str(d) if i % every == 0 else "" for i, d in enumerate(d_values)])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(label)


def band(ax, x, lo, hi, color) -> None:
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)


def legend_below(fig_, ax, ncol: int = 4) -> None:
    handles, labels = ax.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    fig_.legend(seen.values(), seen.keys(), loc="outside lower center", ncol=ncol)


def save(fig_, name: str) -> None:
    for ext in ("pdf", "png"):
        fig_.savefig(cfg.FIGURES_DIR / f"{name}.{ext}", dpi=200)
    plt.close(fig_)
    print(f"figures/{name}.pdf")


def pareto_front(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower-left staircase: points with no other point both faster and more accurate."""
    order = np.argsort(x)
    fx, fy, best = [], [], np.inf
    for i in order:
        if y[i] < best:
            best = y[i]
            fx.append(x[i])
            fy.append(y[i])
    return np.array(fx), np.array(fy)
