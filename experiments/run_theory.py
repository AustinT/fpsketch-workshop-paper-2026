"""Appendix D.7: comparison with the theory of Appendix B.

(1) Per-pair SD and bias on real ZINC pairs (n = 5000 eval set). A sample of
    pairs, half uniformly at random and half stratified by exact T (so that
    high-T pairs, which random pairs rarely are, are represented). For each
    seed, fpsketch (Theorem B.2) and folding + T (Proposition B.4) estimate
    the sampled pairs only, and per-pair sums over seeds give the empirical
    mean and SD. Predicted:
        fpsketch  bias (1 - 3T) omega / d,  SD sqrt((1 - T)(1 + 3T) omega / d)
        folding   bias (1 + T) Gamma1 / (U d),  SD (1 + T) sqrt(Gamma2) / (U sqrt d)
    Each seed's shared offset adds noise to every per-pair mean, so the
    bias comparison is also run with the common features removed
    (variant "common removed", see run_offset.py).
    -> results/theory_pairs.csv.gz (one row per pair x config)

(2) Bias shape on synthetic pairs with controlled (a, b, c): a = b, T on a
    grid, U fixed. Replicate pairs use disjoint feature ids, so (under ideal
    hashing) their estimates are independent: one encode call gives R
    independent draws.
    -> results/theory_synthetic.csv

(3) Size independence (RMSE x sqrt(d)) comes from results/main.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fpx import config as cfg
from fpx import data
from fpx.methods import enc_fold, enc_fpsketch
from fpx.timing import set_threads

N_PAIRS = 20_000
D_REAL = (128, 1024)
T_BINS = np.linspace(0, 1, 21)
COMMON_FRAC = 0.2

# synthetic
SYN_U = (100, 1000)
SYN_T = np.round(np.linspace(0.0, 0.95, 20), 3)
SYN_D = (64, 128, 512)
SYN_M = (1, 4)
SYN_R = 50_000


# ---------------------------------------------------------------------------
# (1) real pairs
# ---------------------------------------------------------------------------


def sample_pairs(T: np.ndarray, n_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n = T.shape[0]
    half = n_pairs // 2
    i = rng.integers(0, n, 4 * half)
    j = rng.integers(0, n, 4 * half)
    ok = i < j
    pi, pj = list(i[ok][:half]), list(j[ok][:half])
    iu, ju = np.triu_indices(n, 1)
    tv = T[iu, ju]
    bins = np.digitize(tv, T_BINS[1:-1])
    per_bin = half // (len(T_BINS) - 1)
    for b in range(len(T_BINS) - 1):
        idx = np.flatnonzero(bins == b)
        pick = rng.choice(idx, min(per_bin, len(idx)), replace=False)
        pi += list(iu[pick])
        pj += list(ju[pick])
    return np.array(pi), np.array(pj)


def pair_stats(coo: data.COO, pi: np.ndarray, pj: np.ndarray) -> pd.DataFrame:
    """a, b, c, U, T, omega, Gamma1, Gamma2 for each pair."""
    starts = np.searchsorted(coo.rows, np.arange(coo.n + 1))
    out = []
    for i, j in zip(pi, pj):
        xi, xc = coo.ids[starts[i] : starts[i + 1]], coo.counts[starts[i] : starts[i + 1]]
        yi, yc = coo.ids[starts[j] : starts[j + 1]], coo.counts[starts[j] : starts[j + 1]]
        keys = np.union1d(xi, yi)
        x = np.zeros(len(keys), np.int64)
        y = np.zeros(len(keys), np.int64)
        x[np.searchsorted(keys, xi)] = xc
        y[np.searchsorted(keys, yi)] = yc
        a, b, c = x.sum(), y.sum(), np.minimum(x, y).sum()
        alpha = np.sort((x - y)[x > y])
        beta = np.sort((y - x)[y > x])
        # Gamma_k = sum_{i,j} min(alpha_i, beta_j)^k, via sorted beta
        cb1, cb2 = np.r_[0, np.cumsum(beta)], np.r_[0, np.cumsum(beta**2)]
        pos = np.searchsorted(beta, alpha, side="right")
        n_above = len(beta) - pos
        g1 = float((cb1[pos] + alpha * n_above).sum())
        g2 = float((cb2[pos] + alpha**2 * n_above).sum())
        U = a + b - c
        out.append((i, j, a, b, c, U, c / U, (a * b - c * c) / U**2, g1, g2))
    return pd.DataFrame(out, columns=["i", "j", "a", "b", "c", "U", "T", "omega", "gamma1", "gamma2"])


def _fold_tmm_pairs(F: np.ndarray, pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    A, B = F[pi], F[pj]
    mins = np.minimum(A, B).sum(1)
    return mins / np.maximum(A.sum(1) + B.sum(1) - mins, 1e-12)


def _tdot_pairs(X: np.ndarray, pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    A, B = X[pi], X[pj]
    dot = (A * B).sum(1)
    return dot / ((A * A).sum(1) + (B * B).sum(1) - dot)


def real_seeds(coo: data.COO, pi: np.ndarray, pj: np.ndarray, seeds: list[int]) -> dict:
    """Per-pair sums of the estimate and its square over `seeds`."""
    set_threads(1)
    acc = {}
    for seed in seeds:
        for d in D_REAL:
            for method, est in (
                ("fpsketch", _tdot_pairs(enc_fpsketch(coo, d, seed), pi, pj)),
                ("fold_tmm", _fold_tmm_pairs(enc_fold(coo, d, seed), pi, pj)),
            ):
                s = acc.setdefault((method, d), [0.0, 0.0, 0])
                s[0] = s[0] + est
                s[1] = s[1] + est**2
                s[2] += 1
    return acc


_SETUP: dict = {}


def _real_setup(fp: str, variant: str):
    key = (fp, variant)
    if key not in _SETUP:
        coo = data.load_zinc(fp)["eval"]
        if variant == "common removed":
            uniq, df = np.unique(coo.ids, return_counts=True)
            coo = coo.drop_features(uniq[df / coo.n > COMMON_FRAC])
        T = data.exact_tmm(coo)
        pi, pj = sample_pairs(T, N_PAIRS, np.random.default_rng(0))
        _SETUP[key] = (coo, pi, pj)
    return _SETUP[key]


def run_real(fps: list[str], n_seeds: int, jobs: int) -> pd.DataFrame:
    frames = []
    for fp in fps:
        for variant in ("all features", "common removed"):
            coo, pi, pj = _real_setup(fp, variant)
            stats = pair_stats(coo, pi, pj)
            chunks = [list(range(s, n_seeds, jobs)) for s in range(jobs)]
            with ProcessPoolExecutor(jobs) as pool:
                parts = list(pool.map(real_seeds, [coo] * jobs, [pi] * jobs, [pj] * jobs, chunks))
            for (method, d) in parts[0]:
                s1 = sum(p[(method, d)][0] for p in parts)
                s2 = sum(p[(method, d)][1] for p in parts)
                k = sum(p[(method, d)][2] for p in parts)
                mean = s1 / k
                df = stats.copy()
                df["fp"], df["variant"], df["method"], df["d"], df["seeds"] = fp, variant, method, d, k
                df["emp_mean"] = mean
                df["emp_sd"] = np.sqrt(np.maximum(s2 / k - mean**2, 0) * k / (k - 1))
                T, U = df["T"], df["U"]
                if method == "fpsketch":
                    df["pred_bias"] = (1 - 3 * T) * df["omega"] / d
                    df["pred_sd"] = np.sqrt((1 - T) * (1 + 3 * T) * df["omega"] / d)
                else:
                    df["pred_bias"] = (1 + T) * df["gamma1"] / (U * d)
                    df["pred_sd"] = (1 + T) * np.sqrt(df["gamma2"]) / (U * np.sqrt(d))
                frames.append(df)
            print(f"real pairs: {fp} / {variant} done", flush=True)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# (2) synthetic pairs
# ---------------------------------------------------------------------------


def synthetic_pairs(U: int, T: float, R: int, first: int = 0) -> tuple[data.COO, int, int, int]:
    """Replicate pairs first .. first+R-1 of binary fingerprints (x, y) with
    a = b, c = round(T U) shared rungs, and union U. Replicate r uses feature
    ids r * U + (0 .. U-1): shared [0, c), then x-only, then y-only.
    """
    c = int(round(T * U))
    a = (U + c) // 2
    b = U + c - a
    base = np.arange(first, first + R, dtype=np.uint64)[:, None] * np.uint64(U)
    x_ids = (base + np.arange(a, dtype=np.uint64)).ravel()
    y_ids = (base + np.r_[np.arange(c), np.arange(a, U)].astype(np.uint64)).ravel()
    rows = np.r_[np.repeat(2 * np.arange(R), a), np.repeat(2 * np.arange(R) + 1, b)]
    ids = np.r_[x_ids, y_ids]
    order = np.argsort(rows, kind="stable")
    coo = data.COO(rows[order], ids[order], np.ones(len(ids), np.int64), np.zeros(len(ids), np.int8), 2 * R)
    return coo, a, b, c


def run_synthetic(R: int, batch_elems: int = 4_000_000) -> pd.DataFrame:
    rows = []
    for U in SYN_U:
        batch = max(1, batch_elems // (2 * U))
        for T in SYN_T:
            for d in SYN_D:
                for m in SYN_M:
                    est = []
                    for first in range(0, R, batch):
                        coo, a, b, c = synthetic_pairs(U, T, min(batch, R - first), first)
                        X = enc_fpsketch(coo, d, seed=0, m=m)
                        est.append(_tdot_pairs(X, np.arange(0, coo.n, 2), np.arange(1, coo.n, 2)))
                    est = np.concatenate(est)
                    Tt, omega = c / U, (a * b - c * c) / U**2
                    rows.append({
                        "U": U, "T": Tt, "a": a, "b": b, "c": c, "omega": omega, "d": d, "m": m, "R": R,
                        "emp_bias": est.mean() - Tt, "emp_bias_se": est.std() / np.sqrt(R), "emp_sd": est.std(),
                        "pred_bias": (1 - 3 * Tt) * omega / d,
                        "pred_sd": np.sqrt((1 - Tt) * (1 + 3 * Tt) * omega / d),
                    })
        print(f"synthetic U={U} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--fps", default="ecfp4,giant")
    p.add_argument("--R", type=int, default=SYN_R)
    p.add_argument("--part", choices=["all", "real", "synthetic"], default="all")
    args = p.parse_args()
    if args.part in ("all", "synthetic"):
        syn = run_synthetic(args.R)
        syn.to_csv(cfg.RESULTS_DIR / "theory_synthetic.csv", index=False)
        print(syn.groupby(["U", "d", "m"]).apply(
            lambda g: pd.Series({"sd_ratio_median": (g.emp_sd / g.pred_sd).median()}), include_groups=False
        ).to_string())
    if args.part in ("all", "real"):
        real = run_real(args.fps.split(","), args.seeds, args.jobs)
        # gzipped (46 MB -> 17 MB) so it fits in git; mtime=0 keeps the bytes reproducible
        real.to_csv(cfg.RESULTS_DIR / "theory_pairs.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
        real["sd_ratio"] = real.emp_sd / real.pred_sd
        print(real.groupby(["fp", "variant", "method", "d"]).sd_ratio.median().to_string())


if __name__ == "__main__":
    main()
