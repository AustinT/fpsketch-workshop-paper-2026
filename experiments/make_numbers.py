"""Every number quoted in the paper text, from the CSVs in results/.

Writes tables/numbers.tex: one definition per number, used in the paper as
\\res{key} (the paper defines \\res; an undefined key prints a red "??key").
Keys are lower case, hyphen separated, with "_" dropped from method names
(fold_tmm -> foldtmm). Re-run after the experiments; no number in the text is
typed by hand.

Conventions:
- seeded metrics: mean over seeds (a per-seed metric, then averaged);
  "offsetsd" = SD over seeds of the per-seed mean signed error.
- times: the seed-0 timing run (minimum of repeats), similarity on the
  device the figures use (MPS when available, else CPU).
- downstream "delta": metric minus the exact-T kernel's metric, same task
  and fp, averaged over seeds then over tasks.

    python make_numbers.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from fpx import config as cfg
from fpx.methods import MAIN_METHODS

R = cfg.RESULTS_DIR
OUT = cfg.HERE / "tables" / "numbers.tex"

NUMBERS: dict[str, str] = {}


def key(*parts) -> str:
    return "-".join(str(int(p)) if isinstance(p, float) and p.is_integer() else str(p) for p in parts).replace("_", "")


def sig(x: float, n: int = 2) -> str:
    """n significant figures, plain decimal notation (keeps trailing zeros)."""
    if x is None or not np.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    decimals = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{decimals}f}"


def put(k: str, value, fmt=sig, **kw) -> None:
    if isinstance(value, str):
        s = value
    else:
        value = float(value)
        s = fmt(abs(value), **kw)
        if value < 0 and s.strip("0.") != "":
            s = "-" + s
    NUMBERS[k] = s.replace("-", r"\ensuremath{-}", 1) if s.startswith("-") else s


def intfmt(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", r"\,")


def pct(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def times(x: float) -> str:
    """A ratio, as e.g. 17 or 2.3 (no unit)."""
    return f"{x:.0f}" if abs(x) >= 10 else f"{x:.1f}"


# ---------------------------------------------------------------------------


def protocol() -> None:
    put("n-eval", cfg.N_EVAL, intfmt)
    put("n-fit", cfg.N_FIT, intfmt)
    put("n-extra", cfg.N_EXTRA, intfmt)
    put("m-default", cfg.DEFAULT_M, intfmt)


def dataset() -> None:
    s = pd.read_csv(R / "dataset_summary.csv")
    for _, r in s.iterrows():
        name = r.fp if r.component in ("all", "ECFP4") else r.component.split(" (")[0].lower().replace(" ", "")
        for col in ("median_nnz", "median_mass", "mean_mass", "max_count", "unique_substructures"):
            put(key("data", name, col.replace("_", "")), r[col], intfmt)
    giant = s[(s.fp == "giant") & (s.component == "all")].iloc[0]
    path = s[s.component.str.startswith("RDKit path")].iloc[0]
    put("data-path-mass-share", path.mean_mass / giant.mean_mass, pct)
    ecfp = s[s.fp == "ecfp4"].iloc[0]
    put("data-nnz-ratio", giant.median_nnz / ecfp.median_nnz, times)
    rad = pd.read_csv(R / "dataset_radius.csv")
    for _, r in rad.iterrows():
        put(key("data-radius", r.radius, "nnz"), r.median_nnz, intfmt)
        put(key("data-radius", r.radius, "unique"), r.unique_substructures, intfmt)


def accuracy(df: pd.DataFrame) -> None:
    acc = df[df.method != "exact"]
    put("seeds-acc", acc[acc.method == "fpsketch"].seed.nunique(), intfmt)
    g = acc.groupby(["fp", "kind", "method", "d"])
    a = pd.DataFrame({
        "rmse": g.rmse.mean(), "bias": g.mean_err.mean(), "offsetsd": g.mean_err.std(),
        "spec": g.spec_rel.mean(), "specaff": g.spec_rel_affine.mean(),
        "q001": g["q0.1_err"].mean(), "q999": g["q99.9_err"].mean(), "q9999abs": g["q99.99_abs_err"].mean(),
    }).reset_index()
    for _, r in a.iterrows():
        for col in ("rmse", "bias", "offsetsd", "spec", "specaff", "q001", "q999", "q9999abs"):
            if np.isfinite(r[col]):
                put(key("acc", r.fp, r.kind, r.method, r.d, col), r[col])
        put(key("acc", r.fp, r.kind, r.method, r.d, "rmsesqrtd"), r.rmse * math.sqrt(r.d))
    # Derived comparisons used in the text.
    for (fp, kind), s in a.groupby(["fp", "kind"]):
        piv = s.pivot(index="method", columns="d", values="rmse")
        if {"fpsketch", "minhash"} <= set(piv.index):
            ratio = (piv.loc["fpsketch"] / piv.loc["minhash"]).dropna()
            put(key("acc", fp, kind, "fpsketch-over-minhash-min"), ratio.min(), times)
            put(key("acc", fp, kind, "fpsketch-over-minhash-max"), ratio.max(), times)
        if "fpsketch" in piv.index:
            fps = s[s.method == "fpsketch"]
            put(key("acc", fp, kind, "fpsketch-maxabsbias"), fps.bias.abs().max())
            rs = fps.rmse * np.sqrt(fps.d)
            put(key("acc", fp, kind, "fpsketch-rmsesqrtd-min"), rs.min())
            put(key("acc", fp, kind, "fpsketch-rmsesqrtd-max"), rs.max())
        if {"fpsketch", "fold_tmm"} <= set(piv.index):
            better = piv.columns[(piv.loc["fold_tmm"] < piv.loc["fpsketch"]).to_numpy()]
            put(key("acc", fp, kind, "foldtmm-beats-fpsketch-from"), str(int(better.min())) if len(better) else "never")
        if "fpsketch" in piv.index:  # every method's RMSE relative to fpsketch at the same d
            for method in piv.index:
                for d, v in (piv.loc[method] / piv.loc["fpsketch"]).dropna().items():
                    put(key("acc", fp, kind, method, d, "over-fpsketch"), v, times)
    fps_all = a[a.method == "fpsketch"]
    rs = fps_all.rmse * np.sqrt(fps_all.d)
    put("acc-fpsketch-rmsesqrtd-min", rs.min())
    put("acc-fpsketch-rmsesqrtd-max", rs.max())
    # Effect of m: tails at the largest d, m = 1 vs default vs 16.
    for fp in cfg.FINGERPRINTS:
        for m in cfg.M_VALUES:
            meth = "fpsketch" if m == cfg.DEFAULT_M else f"fpsketch_m{m}"
            s = a[(a.fp == fp) & (a.kind == "count") & (a.method == meth)]
            for d in (128, 1024, 8192):
                v = s[s.d == d]
                if len(v):
                    put(key("m", fp, m, d, "q9999abs"), v.q9999abs.iloc[0])
                    put(key("m", fp, m, d, "rmse"), v.rmse.iloc[0])
    # Smallest eigenvalue (binary only).
    if "min_eig" in df:
        me = df[df.min_eig.notna()].groupby(["fp", "method", "d"]).min_eig.min().reset_index()
        for _, r in me.iterrows():  # |eigenvalue| < 1e-8 is round-off: print 0
            put(key("eig", r.fp, r.method, r.d), r.min_eig if abs(r.min_eig) > 1e-8 else "0")
        for (fp, method), s in me.groupby(["fp", "method"]):
            neg = s[s.min_eig < -1e-8]
            put(key("eig", fp, method, "maxnegd"), str(int(neg.d.max())) if len(neg) else "none")
            lo = s.min_eig.min()
            put(key("eig", fp, method, "min"), lo if abs(lo) > 1e-8 else "0")


def timing(df: pd.DataFrame) -> None:
    t = df[df.timed == True].copy()  # noqa: E712
    dev = "mps" if "sim_s_mps" in t and t.sim_s_mps.notna().any() else "cpu"
    put("time-device", {"mps": "the MPS GPU backend", "cpu": "CPU"}[dev])
    put("time-device-short", dev.upper())
    for _, r in t.iterrows():
        if r.method == "exact":  # exact T runs on CPU only
            put(key("time", r.fp, r.kind, "exact"), r.sim_s_cpu)
            continue
        sim = r.sim_s_cpu if pd.isna(r[f"sim_s_{dev}"]) else r[f"sim_s_{dev}"]
        put(key("time", r.fp, r.kind, r.method, r.d, "enc"), r.encode_s)
        put(key("time", r.fp, r.kind, r.method, r.d, "sim"), sim)
        put(key("time", r.fp, r.kind, r.method, r.d, "simcpu"), r.sim_s_cpu)
        put(key("time", r.fp, r.kind, r.method, r.d, "total"), r.encode_s + sim)
    # Pareto front of (total time, RMSE), giant count: which methods are on it.
    rm = df[(df.fp == "giant") & (df.kind == "count") & (df.method != "exact")].groupby(["method", "d"]).rmse.mean()
    g = t[(t.fp == "giant") & (t.kind == "count") & t.method.isin(MAIN_METHODS)].copy()
    g["total"] = g.encode_s + np.where(g[f"sim_s_{dev}"].isna(), g.sim_s_cpu, g[f"sim_s_{dev}"])
    g["rmse"] = [rm.get((m, d), np.nan) for m, d in zip(g.method, g.d)]
    g = g.dropna(subset=["rmse"]).sort_values(["total", "rmse"])
    front = g[g.rmse < g.rmse.cummin().shift(fill_value=np.inf)]
    exact_s = float(t[(t.fp == "giant") & (t.kind == "count") & (t.method == "exact")].sim_s_cpu.iloc[0])
    front = front[front.total < exact_s]
    others = front[front.method != "fpsketch"]
    put("pareto-n-front", len(front), intfmt)
    put("pareto-n-front-fpsketch", (front.method == "fpsketch").sum(), intfmt)
    put("pareto-other-methods", ", ".join(sorted(set(others.method))).replace("_", r"\_") or "none")
    put("pareto-others-min-rmse", others.rmse.min() if len(others) else np.nan)
    put("pareto-fpsketch-min-rmse", front[front.method == "fpsketch"].rmse.min())
    # Encode-time ratios at d = 1024 (giant count).
    g = t[(t.fp == "giant") & (t.kind == "count") & (t.d == 1024)].set_index("method")
    for other in ("minhash", "icws", "fold_tmm", "sortslice_tmm"):
        if other in g.index and "fpsketch" in g.index:
            put(key("time-giant-count-1024-enc", other, "over-fpsketch"), g.loc[other, "encode_s"] / g.loc["fpsketch", "encode_s"], times)
    s = pd.read_csv(R / "scaling.csv")
    s["total"] = s.encode_s.fillna(0) + s[f"sim_s_{dev}"].fillna(s.sim_s_cpu) if f"sim_s_{dev}" in s else s.encode_s + s.sim_s_cpu
    for _, r in s.iterrows():
        put(key("scale", r.n, r.method, "total"), r.total)
    piv = s.pivot(index="n", columns="method", values="total")
    for n in (piv.index.min(), piv.index.max()):
        put(key("scale", n, "exact-over-fpsketch"), piv.loc[n, "exact"] / piv.loc[n, "fpsketch"], times)
    put("scale-n-min", piv.index.min(), intfmt)
    put("scale-n-max", piv.index.max(), intfmt)


def offset() -> None:
    o = pd.read_csv(R / "offset.csv")
    o["v"] = np.where(o.variant == "all features", "all", "common")
    put("seeds-offset", o[o.method == "fpsketch"].seed.nunique(), intfmt)
    put("seeds-offset-minhash", o[o.method == "minhash"].seed.nunique(), intfmt)
    for fp, s in o.groupby("fp"):
        var = s.loc[s.v == "common", "variant"].iloc[0]
        put(key("off", fp, "ncommon"), int(var.split(", ")[1].split(" ")[0]), intfmt)
    a = o.groupby(["fp", "v", "method", "d"]).agg(sd=("mean_err", "std"), pair=("sd_err", "mean"), rmse=("rmse", "mean"))
    for (fp, v, method, d), r in a.iterrows():
        put(key("off", fp, v, method, d, "sd"), r.sd)
        put(key("off", fp, v, method, d, "pairsd"), r.pair)
    for (fp, method, d), r in a.reset_index().groupby(["fp", "method", "d"]):
        r = r.set_index("v")
        put(key("off", fp, method, d, "reduction"), r.loc["all", "sd"] / r.loc["common", "sd"], times)


def theory() -> None:
    tp = pd.read_csv(R / "theory_pairs.csv.gz")
    tp = tp[tp.pred_sd > 0]
    tp["v"] = np.where(tp.variant == "all features", "all", "common")
    put("seeds-theory", tp.seeds.max(), intfmt)
    put("theory-pairs", tp.groupby(["fp", "v", "method", "d"]).size().max(), intfmt)
    for (fp, v, method, d), g in tp.groupby(["fp", "v", "method", "d"]):
        put(key("thy", fp, v, method, d, "sdratio"), np.median(g.emp_sd / g.pred_sd), sig, n=3)
    syn = pd.read_csv(R / "theory_synthetic.csv")
    z = (syn.emp_bias - syn.pred_bias) / syn.emp_bias_se
    put("thy-syn-frac-within-2se", (z.abs() <= 2).mean(), pct)
    put("thy-syn-reps", syn.R.max(), intfmt)
    put("thy-syn-sdratio-min", (syn.emp_sd / syn.pred_sd).min(), sig, n=3)
    put("thy-syn-sdratio-max", (syn.emp_sd / syn.pred_sd).max(), sig, n=3)


def downstream() -> None:
    import run_downstream as rd

    def tt(names) -> str:
        return ", ".join(r"\texttt{" + n.replace("_", r"\_") + "}" for n in names)

    put("ds-regression-tasks", tt(rd.REGRESSION))
    put("ds-classification-tasks", tt(rd.CLASSIFICATION))
    put("ds-svm-c", ", ".join(f"{c:g}" for c in rd.SVM_C))
    put("ds-rf-trees", rd.RF_TREES, intfmt)
    ds = pd.read_csv(R / "downstream.csv")
    put("seeds-downstream", ds[ds.method != "exact"].seed.nunique(), intfmt)
    put("ds-n-regression", ds[ds.model == "GP"].task.nunique(), intfmt)
    put("ds-n-classification", ds[ds.model == "SVM"].task.nunique(), intfmt)
    ex = ds[ds.method == "exact"][["task", "fp", "model", "spearman", "auroc"]]
    ex = ex.rename(columns={"spearman": "sp0", "auroc": "au0"})
    k = ds[(ds.method != "exact") & ds.model.isin(["GP", "SVM"])].merge(ex, on=["task", "fp", "model"])
    k["delta"] = np.where(k.model == "GP", k.spearman - k.sp0, k.auroc - k.au0)
    per_task = k.groupby(["fp", "model", "method", "d", "task"]).delta.mean()
    for (fp, model, method, d), v in per_task.groupby(["fp", "model", "method", "d"]):
        put(key("ds", fp, model.lower(), method, d, "delta"), v.mean())
    for (fp, model), v in ex.groupby(["fp", "model"]):
        put(key("ds", fp, model.lower(), "exact"), v.sp0.mean() if model == "GP" else v.au0.mean())
    rf = ds[ds.model == "RF"].groupby(["fp", "method", "d", "task"]).spearman.mean()
    for (fp, method, d), v in rf.groupby(["fp", "method", "d"]):
        put(key("rf", fp, method, d), v.mean())


def retrieval() -> None:
    import run_retrieval

    put("ret-n-queries", run_retrieval.N_QUERIES, intfmt)
    r = pd.read_csv(R / "retrieval.csv")
    put("seeds-retrieval", r.seed.nunique(), intfmt)
    for (fp, method, d), g in r.groupby(["fp", "method", "d"]):
        put(key("ret", fp, method, d, "recall10"), g["recall@10"].mean())
        put(key("ret", fp, method, d, "spearman"), g["spearman"].mean())


def sb_example() -> None:
    s = pd.read_csv(R / "sb_example.csv", dtype={"bits": str})
    for ex, g in s.groupby("example"):
        put(key("sbex", ex, "eig"), g.eigenvalue.min(), sig, n=3)
        put(key("sbex", ex, "n"), len(g), intfmt)
        put(key("sbex", ex, "bits"), len(str(g.bits.iloc[0])), intfmt)


def main() -> None:
    protocol()
    steps = [dataset, lambda: accuracy(pd.read_csv(R / "main.csv")), lambda: timing(pd.read_csv(R / "main.csv")),
             offset, theory, downstream, retrieval, sb_example]
    for step in steps:
        try:
            step()
        except FileNotFoundError as e:
            print(f"skipped ({e.filename} missing)")
    lines = ["% Generated by experiments/make_numbers.py from experiments/results/*.csv. Do not edit.",
             *(rf"\expandafter\def\csname res:{k}\endcsname{{{v}}}" for k, v in sorted(NUMBERS.items()))]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(NUMBERS)} numbers -> {OUT.relative_to(cfg.HERE)}")


if __name__ == "__main__":
    main()
