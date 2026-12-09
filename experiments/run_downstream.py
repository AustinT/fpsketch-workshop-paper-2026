"""Appendix D.8: downstream tasks on TDC ADMET benchmark-group splits.

  GP   regression, kernel a * S + s * I with a constant mean, hyperparameters
       by marginal likelihood (one eigendecomposition of S_train)
  SVM  classification, precomputed kernel S. C is chosen once per task by
       cross-validated AUROC with the exact-T kernel, then used for every kernel
  RF   random forest regression on the raw d-dimensional vectors (fpsketch,
       folded counts, Sort & Slice counts): are fpsketch vectors good raw
       features? (Expected: no; they are made for dot products.)

S is exact T_MM (the reference) or a method's estimate. Both ECFP4 and the
giant fingerprint, d in D_DOWNSTREAM, N_SEEDS_DOWNSTREAM hash seeds. ICWS
is left out: it estimates the same quantity as MinHash, more slowly.
Framing: fpsketch is a fast way to compute T, not a better kernel, so the
figures report differences relative to the exact-T kernel.

Data: TDC ADMET benchmark group (train_val / test scaffold splits), committed
under data/tdc_admet/. Skewed positive targets are modelled as log10.

Writes results/downstream/{task}_{fp}.csv, then results/downstream.csv.
Usage: python run_downstream.py [--tasks caco2_wang,herg] [--fps ecfp4] [--seeds 3] [--jobs 4]
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from fpx import config as cfg
from fpx import data
from fpx.methods import METHODS, SortSlice, enc_fold, enc_fpsketch, similarities
from fpx.timing import set_threads

# name -> model log10(y)?
REGRESSION = {
    "caco2_wang": False,
    "half_life_obach": True,
    "vdss_lombardo": True,
    "clearance_microsome_az": True,
    "clearance_hepatocyte_az": True,
    "ppbr_az": False,
    "lipophilicity_astrazeneca": False,
    "ld50_zhu": False,
}
CLASSIFICATION = ("herg", "ames", "bbb_martins")
D_DOWNSTREAM = (128, 512, 2048)
KERNEL_METHODS = ("fpsketch", "fold_tmm", "fold_tdot", "sortslice_tmm", "minhash", "trf")
SVM_C = (0.1, 1.0, 10.0)
RF_TREES = 300
THREADS = 1  # per worker process; set by run_task
OUT_DIR = cfg.RESULTS_DIR / "downstream"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def gp_predict(S_tr: np.ndarray, S_te_tr: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Exact GP, kernel a*S + s*I, constant mean m; (a, s) by marginal
    likelihood, m profiled out. `y` standardised."""
    w, U = np.linalg.eigh((S_tr + S_tr.T) / 2)
    w = np.maximum(w, 0.0)
    z = U.T @ y
    u1 = U.T @ np.ones_like(y)

    def nll_and_mean(log_params: np.ndarray) -> tuple[float, float]:
        a, s = np.exp(log_params)
        lam = a * w + s
        m = float((u1 * z / lam).sum() / (u1 * u1 / lam).sum())
        r = z - m * u1
        return 0.5 * float((r**2 / lam).sum() + np.log(lam).sum()), m

    best = None
    for init in ([0.0, -1.0], [0.0, -3.0], [1.0, -0.5], [-1.0, -2.0]):
        res = minimize(lambda p: nll_and_mean(p)[0], np.array(init), method="L-BFGS-B",
                       bounds=[(-7.0, 5.0), (-9.0, 2.0)])
        if best is None or res.fun < best.fun:
            best = res
    a, s = np.exp(best.x)
    m = nll_and_mean(best.x)[1]
    alpha = U @ ((z - m * u1) / (a * w + s))
    return m + a * (S_te_tr @ alpha), {"gp_a": float(a), "gp_noise": float(s), "gp_nll": float(best.fun)}


def regression_metrics(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {
        "spearman": float(spearmanr(pred, y).statistic),
        "r2": float(1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
    }


def svm_select_C(S: np.ndarray, n_tr: int, y_tr: np.ndarray) -> float:
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.svm import SVC

    S = (S + S.T) / 2
    grid = GridSearchCV(SVC(kernel="precomputed"), {"C": list(SVM_C)}, scoring="roc_auc",
                        cv=StratifiedKFold(3, shuffle=True, random_state=0))
    grid.fit(S[:n_tr, :n_tr], y_tr)
    return float(grid.best_params_["C"])


def svm_eval(S: np.ndarray, n_tr: int, y_tr: np.ndarray, y_te: np.ndarray, C: float) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.svm import SVC

    S = (S + S.T) / 2
    svm = SVC(kernel="precomputed", C=C).fit(S[:n_tr, :n_tr], y_tr)
    score = svm.decision_function(S[n_tr:, :n_tr])
    return {
        "auroc": float(roc_auc_score(y_te, score)),
        "auprc": float(average_precision_score(y_te, score)),
        "svm_C": C,
    }


def rf_eval(X: np.ndarray, n_tr: int, y: np.ndarray, y_te: np.ndarray, seed: int) -> dict[str, float]:
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(RF_TREES, max_features="sqrt", random_state=seed, n_jobs=THREADS).fit(X[:n_tr], y)
    return regression_metrics(rf.predict(X[n_tr:]), y_te)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def load_task(task: str):
    log_y = REGRESSION.get(task, False)
    parts = []
    for split in ("train_val", "test"):
        df = pd.read_csv(cfg.TDC_DIR / task / f"{split}.csv.gz")
        y = df["Y"].to_numpy(dtype=float)
        parts.append((data.parse(df["Drug"].tolist()), np.log10(y) if log_y else y))
    return parts


def run_task(task: str, fp: str, n_seeds: int, threads: int = 1) -> pd.DataFrame:
    global THREADS
    THREADS = threads
    set_threads(threads)
    t0 = time.perf_counter()
    (mols_tr, y_tr), (mols_te, y_te) = load_task(task)
    n_tr = len(mols_tr)
    coo = data.concat(data.fingerprint_coo(mols_tr, fp), data.fingerprint_coo(mols_te, fp))
    ctx = {"kind": "count", "sortslice": SortSlice(data.take(coo, np.arange(n_tr)), max(D_DOWNSTREAM))}
    regression = task in REGRESSION
    mu, sd = y_tr.mean(), y_tr.std()
    rows = []

    svm_C = None

    def evaluate(method: str, d: int | None, seed: int, S: np.ndarray) -> None:
        nonlocal svm_C
        if regression:
            pred, info = gp_predict(S[:n_tr, :n_tr], S[n_tr:, :n_tr], (y_tr - mu) / sd)
            res = {"model": "GP", **regression_metrics(pred * sd + mu, y_te), **info}
        else:
            if svm_C is None:  # the first call is the exact kernel
                svm_C = svm_select_C(S, n_tr, y_tr)
            res = {"model": "SVM", **svm_eval(S, n_tr, y_tr, y_te, svm_C)}
        rows.append({"task": task, "fp": fp, "method": method, "d": d, "seed": seed, **res})

    evaluate("exact", None, 0, data.exact_tmm(coo))
    for seed in range(n_seeds):
        for key in KERNEL_METHODS:
            m = METHODS[key]
            if not m.seeded and seed > 0:
                continue
            for d, S in similarities(m, coo, list(D_DOWNSTREAM), seed, ctx):
                evaluate(key, d, seed, S)
        if regression:
            for name, enc in (
                ("fpsketch", lambda d: enc_fpsketch(coo, d, seed)),
                ("fold_counts", lambda d: enc_fold(coo, d, seed)),
                ("sortslice_counts", lambda d: ctx["sortslice"].encode(coo, d)),
            ):
                if name == "sortslice_counts" and seed > 0:
                    continue
                for d in D_DOWNSTREAM:
                    res = rf_eval(enc(d), n_tr, y_tr, y_te, seed)
                    rows.append({"task": task, "fp": fp, "method": name, "d": d, "seed": seed, "model": "RF", **res})
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{task}_{fp}.csv", index=False)
    print(f"{task}/{fp}: n_train {n_tr}, n_test {len(mols_te)}, {time.perf_counter() - t0:.0f}s", flush=True)
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join([*REGRESSION, *CLASSIFICATION]))
    p.add_argument("--fps", default=",".join(cfg.FINGERPRINTS))
    p.add_argument("--seeds", type=int, default=cfg.N_SEEDS_DOWNSTREAM)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--force", action="store_true", help="recompute tasks whose CSV exists")
    args = p.parse_args()
    combos = [(t, fp) for t in args.tasks.split(",") for fp in args.fps.split(",")
              if args.force or not (OUT_DIR / f"{t}_{fp}.csv").exists()]  # resumable
    # Largest tasks first, so the pool is not left waiting on one at the end.
    combos.sort(key=lambda c: -len(pd.read_csv(cfg.TDC_DIR / c[0] / "train_val.csv.gz")))
    threads = max(1, (os.cpu_count() or 1) // args.jobs)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(run_task, *zip(*combos), [args.seeds] * len(combos), [threads] * len(combos)))
    df = pd.concat([pd.read_csv(p) for p in sorted(OUT_DIR.glob("*.csv"))], ignore_index=True)
    df.to_csv(cfg.RESULTS_DIR / "downstream.csv", index=False)
    print(f"{len(df)} rows -> results/downstream.csv")


if __name__ == "__main__":
    main()
