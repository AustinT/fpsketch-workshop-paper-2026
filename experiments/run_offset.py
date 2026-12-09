"""Appendix D.5 (c): what causes the per-seed offset?

For a fixed seed, the errors of all pairs share an offset (the per-seed mean
signed error), whose SD over seeds is much larger than independent pair
errors would give. Hypothesis: substructures present in most molecules.
Test: the offset SD over many seeds, with all features vs with the features
present in more than `COMMON_FRAC` of the eval molecules removed (exact T
recomputed on the reduced fingerprint, so both are measured against their
own ground truth).

Count fingerprints, n = 5000. fpsketch at d in D_FPSKETCH; MinHash at
K in D_MINHASH (one signature at max K per seed, prefix trick).
Writes results/offset.csv: one row per (fp, variant, method, d, seed).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from fpx import config as cfg
from fpx import data
from fpx.methods import METHODS, minhash_prefix_counts
from fpx.metrics import error_metrics, pair_values
from fpx.timing import set_threads

COMMON_FRAC = 0.2
D_FPSKETCH = (128, 1024)
D_MINHASH = (128, 1024)
CPU = torch.device("cpu")


def variants(fp: str) -> dict[str, data.COO]:
    coo = data.load_zinc(fp)["eval"]
    df = np.bincount(np.unique(coo.ids, return_inverse=True)[1]) / coo.n  # rows have unique ids
    uniq = np.unique(coo.ids)
    common = uniq[df > COMMON_FRAC]
    return {"all features": coo, f"common removed (>{COMMON_FRAC:.0%}, {len(common)} features)": coo.drop_features(common)}


def exact_path(fp: str, i: int):
    return cfg.CACHE_DIR / f"offset_exact_{fp}_v{i}.npy"


def save_exact(fp: str) -> None:
    """Exact T for each variant, computed once (in the parent) and shared via mmap."""
    for i, coo in enumerate(variants(fp).values()):
        if not exact_path(fp, i).exists():
            np.save(exact_path(fp, i), data.exact_tmm(coo))


def run_seeds(fp: str, seeds: list[int], minhash_seeds: int) -> list[dict]:
    set_threads(1)
    rows = []
    for i, (variant, coo) in enumerate(variants(fp).items()):
        T = np.load(exact_path(fp, i), mmap_mode="r")
        Tp = pair_values(T)
        for seed in seeds:
            m = METHODS["fpsketch"]
            for d in D_FPSKETCH:
                est = m.similarity(m.encode(coo, d, seed, {}), CPU).numpy()
                rows.append({"fp": fp, "variant": variant, "method": "fpsketch", "d": d, "seed": seed,
                             **error_metrics(est, T, Tp, 1.0, matrix=False)})
            if seed < minhash_seeds:
                m = METHODS["minhash"]
                sig = m.encode(coo, max(D_MINHASH), seed, {})
                counts = minhash_prefix_counts(m.tensor(sig, CPU), list(D_MINHASH))
                for k in D_MINHASH:
                    est = (counts[k].to(torch.float32) / k).numpy()
                    rows.append({"fp": fp, "variant": variant, "method": "minhash", "d": k, "seed": seed,
                                 **error_metrics(est, T, Tp, 1.0, matrix=False)})
            print(f"{fp} {variant} seed {seed} done", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--minhash-seeds", type=int, default=30)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--fps", default="ecfp4,giant")
    args = p.parse_args()
    fps = args.fps.split(",")
    for fp in fps:
        save_exact(fp)
    chunks = [(fp, list(range(s, args.seeds, args.jobs))) for fp in fps for s in range(args.jobs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = pool.map(run_seeds, *zip(*chunks), [args.minhash_seeds] * len(chunks))
        rows = [r for res in results for r in res]
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS_DIR / "offset.csv", index=False)
    summary = df.groupby(["fp", "variant", "method", "d"]).agg(
        seeds=("seed", "size"), offset_sd=("mean_err", "std"), bias=("mean_err", "mean"), rmse=("rmse", "mean"),
        pair_sd=("sd_err", "mean"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
