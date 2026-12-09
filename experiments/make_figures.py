"""Every figure and table, from the CSVs in results/ (no computation here).

Seeded metrics are computed per seed (run_main.py); here a line is the mean
over seeds and the band is the min-max range over seeds. Figures whose input
CSV does not exist yet are skipped.

    python make_figures.py            # all
    python make_figures.py pareto     # one (function name without fig_)
"""

from __future__ import annotations

import json
import sys

import matplotlib.lines
import matplotlib.ticker
import numpy as np
import pandas as pd

from fpx import config as cfg
from fpx import plotting as P
from fpx.methods import MAIN_METHODS

R = cfg.RESULTS_DIR
TABLES = cfg.HERE / "tables"
TABLES.mkdir(exist_ok=True)


def _tex(s: str) -> str:
    """Escape LaTeX special characters in plain text."""
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _int(x) -> str:
    return f"{int(round(float(x))):,}".replace(",", r"\,")


def _tabular(path, spec: str, columns: list[str], rows: list[list[str]], header: bool = True) -> None:
    """A booktabs tabular (no float), for \\input in the paper."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    if header:
        lines += [" & ".join(columns) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    path.write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


def _main() -> pd.DataFrame:
    return pd.read_csv(R / "main.csv")


def _agg(df: pd.DataFrame, col: str, by=("method", "d")) -> pd.DataFrame:
    g = df.groupby(list(by))[col]
    return pd.DataFrame({"mean": g.mean(), "lo": g.min(), "hi": g.max(), "sd": g.std(), "seeds": g.size()}).reset_index()


def _lines(ax, df: pd.DataFrame, col: str, methods, transform=lambda d, v: v) -> None:
    a = _agg(df[df.method.isin(methods)], col)
    for key in methods:
        s = a[a.method == key].sort_values("d")
        if s.empty:
            continue
        st = P.style(key)
        x = s.d.to_numpy()
        ax.plot(x, transform(x, s["mean"].to_numpy()), **st)
        if s.seeds.max() > 1:
            P.band(ax, x, transform(x, s.lo.to_numpy()), transform(x, s.hi.to_numpy()), st["color"])


def _methods_for(df: pd.DataFrame, candidates=MAIN_METHODS) -> list[str]:
    present = set(df.method)
    return [m for m in candidates if m in present]


# ---------------------------------------------------------------------------
# Section 5.1 / D.3: accuracy
# ---------------------------------------------------------------------------


def fig_accuracy() -> None:
    """Mean signed error and RMSE vs d: one figure per kind, a row per fp."""
    df = _main()
    for kind in cfg.KINDS:
        sub = df[(df.kind == kind) & (df.method != "exact")]
        if sub.empty:
            continue
        methods = _methods_for(sub)
        fig, axes = P.fig(2, 2, height=1.8)
        for r, fp in enumerate(cfg.FINGERPRINTS):
            s = sub[sub.fp == fp]
            _lines(axes[r, 0], s, "mean_err", methods)
            _lines(axes[r, 1], s, "rmse", methods)
            axes[r, 0].set_yscale("symlog", linthresh=1e-3)
            axes[r, 0].axhline(0, color=P.INK2, lw=0.6)
            axes[r, 1].set_yscale("log")
            axes[r, 0].set_ylabel(f"{P.FP_LABEL[fp]}\nmean signed error")
            axes[r, 1].set_ylabel("RMSE")
            for ax in axes[r]:
                P.d_axis(ax)
        P.legend_below(fig, axes[0, 0], ncol=4)
        P.save(fig, f"accuracy_{kind}")


def fig_tails() -> None:
    """0.1 and 99.9 percentiles of the per-pair error (count fps)."""
    df = _main()
    sub = df[(df.kind == "count") & (df.method != "exact")]
    methods = _methods_for(sub)
    fig, axes = P.fig(2, 2, height=1.8)
    for r, fp in enumerate(cfg.FINGERPRINTS):
        s = sub[sub.fp == fp]
        for c, col in enumerate(["q0.1_err", "q99.9_err"]):
            _lines(axes[r, c], s, col, methods)
            axes[r, c].set_yscale("symlog", linthresh=1e-2)
            axes[r, c].axhline(0, color=P.INK2, lw=0.6)
            P.d_axis(axes[r, c])
        axes[r, 0].set_ylabel(f"{P.FP_LABEL[fp]}\n0.1th percentile of error")
        axes[r, 1].set_ylabel("99.9th percentile of error")
    P.legend_below(fig, axes[0, 0])
    P.save(fig, "tails")


def fig_spectral() -> None:
    """Relative spectral-norm error, raw and after removing the best affine fit."""
    df = _main()
    sub = df[(df.kind == "count") & (df.method != "exact")]
    methods = _methods_for(sub)
    fig, axes = P.fig(2, 2, height=1.8)
    for r, fp in enumerate(cfg.FINGERPRINTS):
        s = sub[sub.fp == fp]
        for c, col in enumerate(["spec_rel", "spec_rel_affine"]):
            _lines(axes[r, c], s, col, methods)
            axes[r, c].set_yscale("log")
            P.d_axis(axes[r, c])
        axes[r, 0].set_ylabel(f"{P.FP_LABEL[fp]}\n" + r"$\|\hat K - K\|_2 / \|K\|_2$")
        axes[r, 1].set_ylabel(r"same, after affine fit")
    P.legend_below(fig, axes[0, 0])
    P.save(fig, "spectral")


# ---------------------------------------------------------------------------
# Section 5.2 / D.4: speed
# ---------------------------------------------------------------------------


def _timed(df: pd.DataFrame, fp="giant", kind="count") -> tuple[pd.DataFrame, str]:
    t = df[(df.fp == fp) & (df.kind == kind) & (df.timed)].copy()
    dev = "mps" if "sim_s_mps" in t and t.sim_s_mps.notna().any() else "cpu"
    t["total_s"] = t.encode_s.fillna(0) + t[f"sim_s_{dev}"]
    return t, dev


def fig_pareto() -> None:
    """Run time vs RMSE (giant count fp): total and encode-only. A line per
    method over d; d = 1024 ringed; grey staircase = Pareto front over every
    configuration; exact T is a vertical line (RMSE 0)."""
    df = _main()
    timed, dev = _timed(df)
    rmse = _agg(df[(df.fp == "giant") & (df.kind == "count")], "rmse")
    t = timed.merge(rmse[["method", "d", "mean"]], on=["method", "d"])
    exact_s = timed.loc[timed.method == "exact", "sim_s_cpu"]
    methods = _methods_for(t)
    fig, axes = P.fig(1, 2, height=2.4)
    for ax, col, xlabel in (
        (axes[0, 0], "total_s", f"total time (s): encode (CPU) + similarity ({dev.upper()})"),
        (axes[0, 1], "encode_s", "encode time (s, CPU)"),
    ):
        for key in methods:
            s = t[t.method == key].sort_values("d")
            st = P.style(key)
            # Line without markers, then one marker per d: size grows with d.
            ax.plot(s[col], s["mean"], color=st["color"], ls=st["linestyle"], lw=1, label=None)
            ax.scatter(s[col], s["mean"], s=_d_size(s.d), marker=st["marker"], color=st["color"],
                       edgecolors="white", linewidths=0.4, zorder=3)
            ax.plot([], [], **st)  # legend entry: line + marker
            ring = s[s.d == 1024]
            ax.scatter(ring[col], ring["mean"], s=_d_size(ring.d) * 3.2, facecolors="none",
                       edgecolors=st["color"], linewidths=0.8, zorder=3)
        # Front over the plotted configurations only (not the m-ablation runs, which are also timed).
        shown = t[t.method.isin(methods)]
        x, y = shown[col].to_numpy(), shown["mean"].to_numpy()
        xe = None
        if col == "total_s" and len(exact_s):
            xe = float(exact_s.iloc[0])
            ax.axvline(xe, **{k: v for k, v in P.style("exact").items() if k in ("color", "label")}, lw=1)
            keep = x < xe  # exact T (RMSE 0) dominates everything slower than it
            x, y = x[keep], y[keep]
        fx, fy = P.pareto_front(x, y)
        if xe is not None and len(fx):  # the front runs on to exact T, where RMSE drops to 0
            fx, fy = np.append(fx, xe), np.append(fy, fy[-1])
        ax.step(fx, fy, where="post", color=P.INK2, lw=2.5, alpha=0.35, zorder=0, label="Pareto front")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel(r"RMSE vs. exact $T$")
    P.legend_below(fig, axes[0, 0], ncol=5)
    ds = [128, 1024, 8192]  # marker-size key
    axes[0, 1].legend([axes[0, 1].scatter([], [], s=_d_size(np.array([d])), marker="o", color=P.INK2) for d in ds],
                      [f"$d={d}$" for d in ds], loc="upper right", fontsize=6, title="marker size", title_fontsize=6,
                      labelspacing=1.0, borderpad=0.8)
    P.save(fig, "pareto")


def _d_size(d) -> np.ndarray:
    """Scatter marker area for dimension d, linear in log2(d): 4 pt^2 at d=128, 40 at 8192."""
    return 4 + 6 * (np.log2(np.asarray(d, dtype=float)) - 7)


def fig_timing() -> None:
    """Encode time and similarity time (each device) vs d, count fps, a row per fp."""
    df = _main()
    fps = [fp for fp in cfg.FINGERPRINTS if ((df.fp == fp) & df.timed & (df.kind == "count")).any()]
    if not fps:
        return
    t0, _ = _timed(df, fps[0])
    devs = [d for d in ("cpu", "mps") if f"sim_s_{d}" in t0 and t0[f"sim_s_{d}"].notna().any()]
    fig, axes = P.fig(len(fps), 1 + len(devs), height=2.0)
    impls = []
    for r, fp in enumerate(fps):
        t, _ = _timed(df, fp)
        methods = _methods_for(t)
        cols = [("encode_s", "encode time (s, CPU)")] + [(f"sim_s_{d}", f"similarity time (s, {d.upper()})") for d in devs]
        exact = t[t.method == "exact"]
        for ax, (col, label) in zip(axes[r], cols):
            for key in methods:
                g = t[t.method == key].sort_values("d")
                ax.plot(g.d, g[col], **P.style(key))
            if col == "sim_s_cpu" and len(exact):
                ax.axhline(float(exact.sim_s_cpu.iloc[0]), color=P.INK, lw=1, label=P.style("exact")["label"])
            ax.set_yscale("log")
            ax.set_ylabel(f"{P.FP_LABEL[fp]}\n{label}" if col == "encode_s" else label)
            P.d_axis(ax, label="$d$ ($= K$ for MinHash, ICWS, TRF)")
        impls.append(t[["fp", "method", "d"] + [c for c in t if c.startswith("sim_impl_")]])
    P.legend_below(fig, axes[0, -1], ncol=5)
    P.save(fig, "timing")
    # the similarity implementation reported for each (method, device): the faster candidate
    pd.concat(impls).dropna(axis=1, how="all").to_csv(TABLES / "timing_impl.csv", index=False)


def fig_scaling() -> None:
    """Total time vs n (giant count, d = 1024)."""
    if not (R / "scaling.csv").exists():
        return
    s = pd.read_csv(R / "scaling.csv")
    dev = "mps" if "sim_s_mps" in s and s.sim_s_mps.notna().any() else "cpu"
    s["total_s"] = s.encode_s + s[f"sim_s_{dev}"].fillna(s.sim_s_cpu)
    fig, axes = P.fig(1, 1, height=3.0, width=3.6)
    ax = axes[0, 0]
    for key in ["exact", *MAIN_METHODS]:
        g = s[s.method == key].sort_values("n")
        if len(g):
            ax.plot(g.n, g.total_s, **({**P.style(key), "marker": "o"} if key == "exact" else P.style(key)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ns = sorted(s.n.unique())
    ax.set_xticks(ns, [f"{n:,}" for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("$n$ (molecules)")
    ax.set_ylabel(f"total time (s), similarity on {dev.upper()}")
    P.legend_below(fig, ax, ncol=3)
    P.save(fig, "scaling")


def table_hardware() -> None:
    metas = sorted((R / "main").glob("*.json"))
    if not metas:
        return
    hw = json.loads(metas[0].read_text())["hardware"]
    _tabular(TABLES / "hardware.tex", "ll", ["", ""], [[_tex(k.replace("_", " ")), r"\texttt{" + _tex(str(v)) + "}"]
                                                       for k, v in hw.items() if str(v)], header=False)
    print("tables/hardware.tex")


# ---------------------------------------------------------------------------
# D.5 seeds, D.6 m
# ---------------------------------------------------------------------------


def fig_seed_offset() -> None:
    """(a) The per-seed mean signed error (each seed a dot) vs d, count fps."""
    df = _main()
    methods = ["fpsketch", "minhash", "trf", "fold_tmm"]
    fig, axes = P.fig(1, 2, height=2.0)
    for ax, fp in zip(axes[0], cfg.FINGERPRINTS):
        s = df[(df.fp == fp) & (df.kind == "count") & df.method.isin(methods)]
        for i, key in enumerate(methods):
            g = s[s.method == key]
            jitter = 2 ** ((i - 1.5) * 0.07)
            st = P.style(key)
            ax.plot(g.d * jitter, g.mean_err, st["marker"], color=st["color"], ms=3, alpha=0.7, label=st["label"])
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.axhline(0, color=P.INK2, lw=0.6)
        ax.set_title(P.FP_LABEL[fp])
        P.d_axis(ax)
    axes[0, 0].set_ylabel("per-seed mean signed error")
    P.legend_below(fig, axes[0, 0])
    P.save(fig, "seed_offset")


def fig_offset_ablation() -> None:
    """(c) Offset SD over seeds with all features vs common features removed."""
    if not (R / "offset.csv").exists():
        return
    o = pd.read_csv(R / "offset.csv")
    o["variant_short"] = np.where(o.variant.str.startswith("all"), "all features", "common removed")
    summ = o.groupby(["fp", "method", "d", "variant_short"]).agg(
        offset_sd=("mean_err", "std"), pair_sd=("sd_err", "mean"), seeds=("seed", "size")).reset_index()
    summ.to_csv(TABLES / "offset_ablation.csv", index=False)
    print(summ.to_string(index=False))
    fig, axes = P.fig(1, 2, height=2.0)
    for ax, fp in zip(axes[0], cfg.FINGERPRINTS):
        s = summ[summ.fp == fp]
        labels, x = [], 0
        for key in ("fpsketch", "minhash"):
            for d in sorted(s[s.method == key].d.unique()):
                for v, alpha in (("all features", 1.0), ("common removed", 0.45)):
                    row = s[(s.method == key) & (s.d == d) & (s.variant_short == v)]
                    if len(row):
                        ax.bar(x, row.offset_sd.iloc[0], color=P.style(key)["color"], alpha=alpha, width=0.8,
                               label=v if (key == "fpsketch" and d == s.d.min()) else None)
                    x += 1
                labels.append((x - 1.5, f"{P.style(key)['label']}\n$d={d}$"))
                x += 0.6
        ax.set_xticks([p for p, _ in labels], [l for _, l in labels], fontsize=6)
        ax.set_yscale("log")
        ax.set_title(P.FP_LABEL[fp])
        ax.grid(False, axis="x")
    axes[0, 0].set_ylabel("SD over seeds of the\nper-seed mean error")
    axes[0, 0].legend(fontsize=6)
    P.save(fig, "offset_ablation")


def fig_effect_of_m() -> None:
    """D.6: RMSE, extreme tail and encode time for m blocks (count fps)."""
    df = _main()
    df = df[(df.kind == "count") & df.method.str.startswith("fpsketch")]
    fig, axes = P.fig(2, 3, height=1.8)
    for r, fp in enumerate(cfg.FINGERPRINTS):
        s = df[df.fp == fp]
        for m, color in P.M_COLORS.items():
            g = s[s.m == m]
            if g.empty:
                continue
            for c, col in enumerate(["rmse", "q99.99_abs_err"]):
                a = _agg(g, col, by=("d",))
                axes[r, c].plot(a.d, a["mean"] * (np.sqrt(a.d) if col == "rmse" else 1), color=color, marker="o",
                                label=f"$m={m}$")
            t = g[g.timed]
            axes[r, 2].plot(t.d, t.encode_s, color=color, marker="o")
        axes[r, 0].set_ylabel(f"{P.FP_LABEL[fp]}\n" + r"RMSE $\times \sqrt{d}$")
        axes[r, 1].set_ylabel(r"99.99th pct of $|$error$|$")
        axes[r, 1].set_yscale("log")
        axes[r, 2].set_ylabel("encode time (s)")
        axes[r, 2].set_yscale("log")
        for ax in axes[r]:
            P.d_axis(ax, every=2)
    P.legend_below(fig, axes[0, 0], ncol=5)
    P.save(fig, "effect_of_m")


# ---------------------------------------------------------------------------
# D.7 theory
# ---------------------------------------------------------------------------


def fig_theory() -> None:
    if (R / "theory_pairs.csv.gz").exists():
        tp = pd.read_csv(R / "theory_pairs.csv.gz")
        tp = tp[tp.variant == "all features"]
        fig, axes = P.fig(2, 2, height=2.0)
        for r, fp in enumerate(cfg.FINGERPRINTS):
            for c, method in enumerate(["fpsketch", "fold_tmm"]):
                ax = axes[r, c]
                s = tp[(tp.fp == fp) & (tp.method == method) & (tp.pred_sd > 0)]  # drops identical pairs
                if s.empty:
                    continue
                for d, color in zip(sorted(s.d.unique()), [P.BLUE, P.ORANGE]):
                    g = s[s.d == d]
                    ax.plot(g.pred_sd, g.emp_sd, ".", ms=1, alpha=0.3, color=color, label=f"$d={d}$ (median ratio "
                            f"{np.median(g.emp_sd / g.pred_sd):.3f})")
                lim = [s[["pred_sd", "emp_sd"]].min().min(), s[["pred_sd", "emp_sd"]].max().max()]
                ax.plot(lim, lim, color=P.INK2, lw=0.7)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                ax.set_xlabel("predicted SD")
                ax.set_ylabel(f"{P.FP_LABEL[fp]}\nempirical SD" if c == 0 else "empirical SD")
                ax.set_title(P.style(method)["label"] + f" ({int(s.seeds.max())} seeds)")
                ax.legend(fontsize=6, markerscale=6)
        P.save(fig, "theory_sd")

        # bias by T bin, real pairs, with common features removed (smaller offset)
        tp = pd.read_csv(R / "theory_pairs.csv.gz")
        fig, axes = P.fig(2, 2, height=2.0)
        bins = np.linspace(0, 1, 11)
        for r, fp in enumerate(cfg.FINGERPRINTS):
            for c, method in enumerate(["fpsketch", "fold_tmm"]):
                ax = axes[r, c]
                for variant, ls in (("all features", ":"), ("common removed", "-")):
                    s = tp[(tp.fp == fp) & (tp.method == method) & (tp.variant == variant)]
                    for d, color in zip(sorted(s.d.unique()), [P.BLUE, P.ORANGE]):
                        g = s[s.d == d].assign(b=lambda x: np.digitize(x["T"], bins))
                        m = g.groupby("b").agg(T=("T", "mean"), emp=("emp_mean", "mean"), Tm=("T", "mean"),
                                               pred=("pred_bias", "mean"))
                        ax.plot(m["T"], (m.emp - m.Tm) * d, ls=ls, marker="o", ms=2, color=color,
                                label=f"measured, $d={d}$, {variant}")
                        if variant == "common removed":
                            ax.plot(m["T"], m.pred * d, color=color, lw=2.5, alpha=0.3, label=f"predicted, $d={d}$")
                ax.axhline(0, color=P.INK2, lw=0.6)
                ax.set_xlabel("exact $T$")
                ax.set_ylabel(f"{P.FP_LABEL[fp]}\nbias $\\times d$" if c == 0 else r"bias $\times d$")
                ax.set_title(P.style(method)["label"])
        P.legend_below(fig, axes[0, 0], ncol=3)
        P.save(fig, "theory_bias_real")

    if (R / "theory_synthetic.csv").exists():
        sy = pd.read_csv(R / "theory_synthetic.csv")
        Us = sorted(sy.U.unique())
        fig, axes = P.fig(1, len(Us), height=2.2)
        T = np.linspace(0, 1, 200)
        bound = (1 - T) * np.abs(1 - 9 * T**2) / 4
        for ax, U in zip(axes[0], Us):
            s = sy[sy.U == U]
            for (d, m), g in s.groupby(["d", "m"]):
                color = P.M_COLORS.get(m, P.BLUE)
                ax.errorbar(g["T"], g.emp_bias * d, yerr=2 * g.emp_bias_se * d, fmt="o", ms=2, lw=0.6,
                            color=color, alpha=0.8, label=f"$m={m}$" if d == s.d.min() else None)
            g = s[(s.d == s.d.min()) & (s.m == s.m.min())]
            ax.plot(g["T"], g.pred_bias * g.d, color=P.INK, lw=1, label=r"$(1-3T)\omega$")
            ax.plot(T, bound, color=P.INK2, ls="--", lw=0.8, label="uniform bound")
            ax.plot(T, -bound, color=P.INK2, ls="--", lw=0.8)
            ax.axhline(0, color=P.INK2, lw=0.5)
            ax.set_title(f"synthetic pairs, $U={U}$, $a=b$")
            ax.set_xlabel("$T$")
        axes[0, 0].set_ylabel(r"bias $\times d$")
        axes[0, 0].legend(fontsize=6)
        P.save(fig, "theory_bias_synthetic")


def fig_size_independence() -> None:
    """RMSE x sqrt(d) vs d for every fingerprint: flat (~0.585) for fpsketch."""
    df = _main()
    df = df[df.method.isin(["fpsketch", "fold_tmm", "minhash"])]
    fig, axes = P.fig(1, 3, height=2.0)
    combos = [("ecfp4", "binary"), ("ecfp4", "count"), ("giant", "count")]
    for ax, key in zip(axes[0], ["fpsketch", "fold_tmm", "minhash"]):
        for (fp, kind), ls, mk in zip(combos, ["-", "--", ":"], ["o", "s", "^"]):
            s = df[(df.method == key) & (df.fp == fp) & (df.kind == kind)]
            a = _agg(s, "rmse", by=("d",))
            ax.plot(a.d, a["mean"] * np.sqrt(a.d), ls=ls, marker=mk, color=P.style(key)["color"],
                    label=f"{kind} {P.FP_LABEL[fp]}")
        if key == "fpsketch":
            ax.axhline(0.585, color=P.INK2, lw=0.6)
        if key == "fold_tmm":  # spans an order of magnitude; the others are near-flat
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(P.style(key)["label"])
        P.d_axis(ax, every=2)
    axes[0, 0].set_ylabel(r"RMSE $\times \sqrt{d}$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend([matplotlib.lines.Line2D([], [], color=P.INK2, ls=ls, marker=mk) for ls, mk in
                zip(["-", "--", ":"], ["o", "s", "^"])], labels, loc="outside lower center", ncol=3)
    P.save(fig, "size_independence")


# ---------------------------------------------------------------------------
# D.8 downstream, D.9 S-B, D.2 dataset
# ---------------------------------------------------------------------------


def fig_downstream() -> None:
    if not (R / "downstream.csv").exists():
        return
    ds = pd.read_csv(R / "downstream.csv")
    panels = [("GP", "spearman", r"$\Delta$ Spearman vs. exact $T$"), ("SVM", "auroc", r"$\Delta$ AUROC vs. exact $T$"),
              ("RF", "spearman", "Spearman (raw features)")]
    fig, axes = P.fig(2, 3, height=2.0)
    for r, fp in enumerate(cfg.FINGERPRINTS):
        for c, (model, col, label) in enumerate(panels):
            ax = axes[r, c]
            s = ds[(ds.fp == fp) & (ds.model == model)]
            if s.empty:
                continue
            if model != "RF":
                ref = s[s.method == "exact"].set_index("task")[col]
                s = s[s.method != "exact"].assign(delta=lambda x: x[col] - x.task.map(ref))
                y = "delta"
                ax.axhline(0, color=P.INK, lw=0.8)
            else:
                y = col
            per_seed = s.groupby(["method", "d", "seed"])[y].mean().reset_index()  # mean over tasks
            _lines(ax, per_seed.rename(columns={y: "v"}), "v", [m for m in P.STYLE if m in set(s.method)])
            ax.set_ylabel(f"{P.FP_LABEL[fp]}\n{label}" if c == 0 else label)
            ax.set_title(f"{model} ({s.task.nunique()} tasks)")
            P.d_axis(ax, d_values=sorted(s.d.dropna().unique().astype(int)))
    P.legend_below(fig, axes[0, 0], ncol=4)
    P.save(fig, "downstream")
    ds.groupby(["model", "task", "fp", "method", "d"], dropna=False)[["spearman", "auroc", "r2"]].mean().to_csv(
        TABLES / "downstream_per_task.csv")


def fig_retrieval() -> None:
    if not (R / "retrieval.csv").exists():
        return
    rt = pd.read_csv(R / "retrieval.csv")
    fig, axes = P.fig(1, 2, height=2.0)
    for ax, fp in zip(axes[0], cfg.FINGERPRINTS):
        s = rt[rt.fp == fp]
        _lines(ax, s, "recall@10", [m for m in MAIN_METHODS if m in set(s.method)])
        ax.set_title(P.FP_LABEL[fp])
        P.d_axis(ax, d_values=sorted(s.d.unique()))
    axes[0, 0].set_ylabel("recall@10")
    P.legend_below(fig, axes[0, 0])
    P.save(fig, "retrieval")


def fig_min_eig() -> None:
    df = _main()
    df = df[(df.kind == "binary") & df.min_eig.notna()] if "min_eig" in df else df.iloc[:0]
    if df.empty:
        return
    fig, axes = P.fig(1, 2, height=2.0)
    for ax, fp in zip(axes[0], cfg.FINGERPRINTS):
        s = df[df.fp == fp]
        if s.empty:
            continue
        _lines(ax, s, "min_eig", [m for m in ("sb", "sb_noclip", "fold_tmm", "fpsketch") if m in set(s.method)])
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.axhline(0, color=P.INK2, lw=0.6)
        ax.set_title(f"binary {P.FP_LABEL[fp]}, $n={int(s.n.max())}$")
        P.d_axis(ax)
    axes[0, 0].set_ylabel("smallest eigenvalue")
    P.legend_below(fig, axes[0, 0])
    P.save(fig, "min_eig")


def fig_dataset() -> None:
    if not (R / "dataset_mols.csv").exists():
        return
    mols = pd.read_csv(R / "dataset_mols.csv")
    per = pd.read_csv(R / "dataset_per_mol.csv")
    fig, axes = P.fig(1, 4, height=2.0, gridspec_kw={"width_ratios": [1, 1, 1.5, 1.5]})
    for ax, col, label in ((axes[0, 0], "mol_wt", "mol. weight"), (axes[0, 1], "heavy_atoms", "heavy atoms")):
        v = mols[col]
        bins = np.arange(v.min() - 0.5, v.max() + 1.5) if col == "heavy_atoms" else 30
        for s, color in (("eval", P.BLUE), ("fit", P.ORANGE)):
            ax.hist(mols[mols.set == s][col], bins=bins, histtype="step", density=True, color=color,
                    label=f"{s} set ({(mols.set == s).sum()})")
        ax.set_xlabel(label)
        ax.set_yticks([])
    P.legend_below(fig, axes[0, 0], ncol=2)
    groups = [("ecfp4", "ECFP4")] + [("giant", c) for c in per[per.fp == "giant"].component.unique()]
    for ax, col, label in ((axes[0, 2], "nnz", "substructures per molecule"), (axes[0, 3], "mass", "total count per molecule")):
        data_ = [per[(per.fp == fp) & (per.component == c)][col] for fp, c in groups]
        ax.boxplot(data_, orientation="horizontal", showfliers=False, widths=0.6,
                   medianprops={"color": P.INK})
        ax.set_yticks(range(1, len(groups) + 1), ["ECFP4" if fp == "ecfp4" else ("Giant" if c == "all" else c)
                                                  for fp, c in groups], fontsize=6)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.invert_yaxis()
    P.save(fig, "dataset")
    summ = pd.read_csv(R / "dataset_summary.csv")
    rows = []
    for _, r in summ.iterrows():
        name = P.FP_LABEL.get(r.fp, r.fp) if r.component in ("all", "ECFP4") else r"\quad " + _tex(r.component)
        rows.append([name, *(_int(r[c]) for c in ("median_nnz", "median_mass", "max_count", "unique_substructures"))])
    _tabular(TABLES / "dataset_summary.tex", "lrrrr",
             ["fingerprint", "median nnz", "median total count", "max count", "unique substructures"], rows)
    rad = pd.read_csv(R / "dataset_radius.csv")
    _tabular(TABLES / "dataset_radius.tex", "rrr", ["radius", "median nnz", "unique substructures"],
             [[_int(r.radius), _int(r.median_nnz), _int(r.unique_substructures)] for _, r in rad.iterrows()])
    print("tables/dataset_summary.tex, tables/dataset_radius.tex")


def main() -> None:
    names = sys.argv[1:]
    fns = {k[4:] if k.startswith("fig_") else k: v for k, v in globals().items()
           if k.startswith(("fig_", "table_")) and callable(v)}
    for name, fn in fns.items():
        if names and name not in names:
            continue
        try:
            fn()
        except FileNotFoundError as e:
            print(f"skip {name}: {e.filename} missing")
        except Exception as e:  # e.g. partial results: report, keep going
            import traceback

            print(f"FAILED {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=-2)
            P.plt.close("all")


if __name__ == "__main__":
    main()
