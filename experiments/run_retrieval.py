"""Appendix D.8: similarity search.

N_QUERIES held-out ZINC molecules (the 'extra' split) against the n = 5000
eval set as the database; exact T_MM on the full fingerprint is the ground
truth. Per query: recall@k (the fraction of the estimate's top k whose exact
similarity is at least the exact k-th best, so exact ties are not
penalised; estimate ties broken at random), Spearman correlation over the
database, the error SD across the database (the part of the error that can
reorder candidates), and the mean signed error on the exact top 10.
Averaged over queries. Count fingerprints, ECFP4 and giant, d in
D_RETRIEVAL, N_SEEDS_DOWNSTREAM seeds. ICWS omitted (same estimator as MinHash).

Writes results/retrieval.csv.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fpx import config as cfg
from fpx import data
from fpx.methods import METHODS, SortSlice, similarities
from fpx.timing import set_threads

N_QUERIES = 250
D_RETRIEVAL = (128, 512, 2048)
METHOD_KEYS = ("fpsketch", "fold_tmm", "fold_tdot", "sortslice_tmm", "minhash", "trf")
KS = (1, 10, 50)


def _rowwise_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra**2).sum(axis=1) * (rb**2).sum(axis=1))


def retrieval_metrics(est: np.ndarray, true: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    est_tb = est + rng.uniform(0, 1e-9, size=est.shape)  # MinHash estimates tie a lot
    order_true = -np.sort(-true, axis=1)
    out = {}
    for k in KS:
        top = np.argpartition(-est_tb, k - 1, axis=1)[:, :k]
        out[f"recall@{k}"] = float((np.take_along_axis(true, top, axis=1) >= order_true[:, k - 1 : k]).mean())
    out["spearman"] = float(_rowwise_spearman(est, true).mean())
    out["within_query_err_sd"] = float((est - true).std(axis=1).mean())
    top10 = np.argpartition(-true, 9, axis=1)[:, :10]
    err10 = np.take_along_axis(est - true, top10, axis=1)
    out["mean_err_top10"] = float(err10.mean())
    out["rmse_top10"] = float(np.sqrt((err10**2).mean()))
    return out


def run_fp(fp: str, n_seeds: int) -> list[dict]:
    set_threads(1)
    z = data.load_zinc(fp)
    q, db = z["extra"].head(N_QUERIES), z["eval"]
    coo = data.concat(q, db)
    true = data.exact_tmm(q, db)
    ctx = {"kind": "count", "sortslice": SortSlice(z["fit"], max(D_RETRIEVAL))}
    rows = []
    for seed in range(n_seeds):
        for key in METHOD_KEYS:
            m = METHODS[key]
            if not m.seeded and seed > 0:
                continue
            for d, est in similarities(m, coo, list(D_RETRIEVAL), seed, ctx, n_a=N_QUERIES):
                res = retrieval_metrics(est, true, np.random.default_rng(seed))
                rows.append({"fp": fp, "method": key, "d": d, "seed": seed, **res})
                print(f"{fp} {key} d={d} seed {seed}: recall@10 {res['recall@10']:.3f}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fps", default=",".join(cfg.FINGERPRINTS))
    p.add_argument("--seeds", type=int, default=cfg.N_SEEDS_DOWNSTREAM)
    args = p.parse_args()
    fps = args.fps.split(",")
    with ProcessPoolExecutor(len(fps)) as pool:
        rows = [r for res in pool.map(run_fp, fps, [args.seeds] * len(fps)) for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS_DIR / "retrieval.csv", index=False)
    print(df.groupby(["fp", "method", "d"])[["recall@10", "spearman"]].mean().to_string())


if __name__ == "__main__":
    main()
