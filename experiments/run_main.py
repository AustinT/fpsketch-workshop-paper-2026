"""Main experiment: accuracy of every method, and its timing (section 5,
appendix D.3, D.4 (a, b, d), D.5 (a), D.6, D.9 (min eigenvalue)).

One *job* = one (fingerprint, kind, seed). It encodes the n = 5000 eval
molecules with every method at every d, computes the n x n similarity matrix,
and writes one CSV row of metrics (`fpx.metrics`) per (method, d) to
`results/main/{fp}_{kind}_s{seed}.csv`.

The seed-0 job of each (fingerprint, kind) is the *timing* job: it also times
every encode and similarity step (on every device in --devices), and exact
T_MM. It must run on an otherwise idle machine. In it, MinHash/ICWS/TRF encode
each K separately (ICWS only up to `ICWS_TIMING_MAX_K`, plus K_MAX). In the
other jobs, MinHash-type methods encode K_MAX once and score every K < K_MAX
as a prefix of it (the prefix trick: identical to encoding K separately).

Usage:
    python run_main.py all --seeds 10 --jobs 4 --devices cpu,mps
        phase 1: timing jobs, one at a time, all threads
        phase 2: the other seeds, --jobs at a time, one thread each
        then collect into results/main.csv
    python run_main.py job --fp giant --kind count --seed 3      # one job
    python run_main.py collect
Options for quick checks: --n 500 --d 128,1024 --methods fpsketch,minhash
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import torch

from fpx import config as cfg
from fpx import data
from fpx.methods import METHODS, Method, SortSlice, minhash_prefix_counts, sim_dot, trf_from_sig
from fpx.metrics import error_metrics, pair_values, spectral_norm
from fpx.timing import hardware_info, set_threads, time_it, time_similarity

OUT_DIR = cfg.RESULTS_DIR / "main"
# Appendix D.9 (is the S-B correction PSD?): smallest eigenvalue of the
# estimated Gram matrix, for these methods on binary fingerprints only.
MIN_EIG_METHODS = ("sb", "sb_noclip", "fold_tmm", "fpsketch")
LOG_DIR = cfg.LOGS_DIR / "main"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Job:
    def __init__(self, args: argparse.Namespace) -> None:
        self.fp, self.kind, self.seed = args.fp, args.kind, args.seed
        self.timing = args.seed == cfg.TIMING_SEED and not args.no_timing
        self.devices = [torch.device(d) for d in args.devices.split(",")]
        self.acc_device = self.devices[0] if self.timing else torch.device("cpu")
        self.d_values = [int(x) for x in args.d.split(",")] if args.d else list(cfg.D_VALUES)
        self.kmax = max(self.d_values)
        z = data.load_zinc(self.fp)
        self.coo = z["eval"].as_kind(self.kind).head(args.n)
        self.n = self.coo.n
        self.ctx = {"kind": self.kind, "sortslice": SortSlice(z["fit"].as_kind(self.kind), self.kmax)}
        wanted = args.methods.split(",") if args.methods else list(METHODS)
        self.methods = [
            m for k, m in METHODS.items()
            if k in wanted and self.kind in m.kinds and (m.seeded or self.seed == cfg.TIMING_SEED)
        ]
        self.rows: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {"rdkit_s_n5000": z["rdkit_s"], "timing": self.timing}

    # ---- exact reference ---------------------------------------------------
    def exact(self) -> None:
        if self.timing:
            t, mins = time_it(lambda: data.exact_mins(self.coo))
            data.save_exact(self.fp, self.kind, mins, self.coo.mass())
            self.rows.append(self._row("exact", None, None, {"cpu": t}, {"cpu": "sparse-unary-matmul (scipy)"}))
            log(f"exact T_MM: {t:.2f}s")
        self.T, mins, mass = data.load_exact(self.fp, self.kind, self.n)
        self.T_pairs = pair_values(self.T)
        self.T_norm = spectral_norm(self.T.astype(np.float32))
        self.meta.update(
            n=self.n,
            nnz_per_mol=float(self.coo.nnz().mean()),
            mass_per_mol=float(mass.mean()),
            mean_T=float(self.T_pairs.mean()),
            T_norm=self.T_norm,
        )

    # ---- rows --------------------------------------------------------------
    def _row(self, method: str, d: int | None, enc_s: float | None, sim_s: dict, impl: dict, **metrics) -> dict:
        m = METHODS.get(method)
        row = {
            "fp": self.fp, "kind": self.kind, "n": self.n, "seed": self.seed,
            "method": method, "m": m.m if m else None, "d": d, "timed": enc_s is not None or bool(sim_s),
            "encode_s": enc_s,
        }
        for dev in ("cpu", "mps", "cuda"):
            row[f"sim_s_{dev}"] = sim_s.get(dev)
            row[f"sim_impl_{dev}"] = impl.get(dev)
        row.update(metrics)
        return row

    def score(self, method: Method, d: int, est: torch.Tensor, enc_s=None, sim_s=None, impl=None) -> None:
        t0 = time.perf_counter()
        min_eig = self.kind == "binary" and method.key in MIN_EIG_METHODS
        metrics = error_metrics(est.cpu().numpy(), self.T, self.T_pairs, self.T_norm, min_eig=min_eig)
        self.rows.append(self._row(method.key, d, enc_s, sim_s or {}, impl or {}, **metrics))
        times = f" enc {enc_s:.4f}s sim " + " ".join(f"{k} {v:.4f}s" for k, v in sim_s.items()) if enc_s is not None else ""
        log(
            f"{method.key:>14} d={d:5d} mean {metrics['mean_err']:+.5f} rmse {metrics['rmse']:.5f}"
            f"{times} (metrics {time.perf_counter() - t0:.1f}s)"
        )

    def time_similarity(self, method: Method, rep: np.ndarray):
        """Fastest implementation per device; the estimate from acc_device."""
        return time_similarity(method, rep, self.devices, keep=self.acc_device)

    # ---- methods -------------------------------------------------------------
    def run_dense(self, method: Method) -> None:
        for d in self.d_values:
            if self.timing:
                t_enc, rep = time_it(lambda: method.encode(self.coo, d, self.seed, self.ctx))
                sim_s, impl, est = self.time_similarity(method, rep)
                self.score(method, d, est, t_enc, sim_s, impl)
            else:
                rep = method.encode(self.coo, d, self.seed, self.ctx)
                self.score(method, d, method.similarity(rep, self.acc_device))

    def run_signature(self, method: Method) -> None:
        """MinHash / ICWS, and TRF on the MinHash samples."""
        trf = METHODS["trf"] if method.key == "minhash" and "trf" in [m.key for m in self.methods] else None
        enc = lambda k: method.encode(self.coo, k, self.seed, self.ctx)
        timed_ks = []
        if self.timing:
            cap = cfg.ICWS_TIMING_MAX_K if method.key == "icws" else self.kmax
            timed_ks = [k for k in self.d_values if k <= cap or k == self.kmax]
        sig_max = None
        for k in timed_ks:
            t_enc, sig = time_it(lambda: enc(k))
            sim_s, impl, est = self.time_similarity(method, sig)
            self.score(method, k, est, t_enc, sim_s, impl)
            if trf is not None:
                t_trf, F = time_it(lambda: trf_from_sig(sig, self.seed))
                sim_s, impl, est = self.time_similarity(trf, F)
                self.score(trf, k, est, t_enc + t_trf, sim_s, impl)
            if k == self.kmax:
                sig_max = sig
            del est
        rest = [k for k in self.d_values if k not in timed_ks]
        if not rest:
            return
        if sig_max is None:
            sig_max = enc(self.kmax)
        counts = minhash_prefix_counts(method.tensor(sig_max, self.acc_device), rest)
        for k in rest:
            self.score(method, k, counts.pop(k).to(torch.float32) / k)
            if trf is not None:
                F = trf_from_sig(sig_max[:, :k], self.seed)
                self.score(trf, k, sim_dot(trf.tensor(F, self.acc_device)))

    def run(self) -> None:
        log(f"job {self.fp}/{self.kind} seed {self.seed} n={self.n} timing={self.timing} "
            f"devices={[d.type for d in self.devices]} torch threads {torch.get_num_threads()}")
        self.exact()
        for method in self.methods:
            if method.key == "trf":
                continue  # computed with MinHash, from the same signature
            if method.signature:
                self.run_signature(method)
            else:
                self.run_dense(method)
        if "trf" in [m.key for m in self.methods] and "minhash" not in [m.key for m in self.methods]:
            raise ValueError("trf needs minhash in --methods")


def job_tag(fp: str, kind: str, seed: int) -> str:
    return f"{fp}_{kind}_s{seed}"


def run_job(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    job = Job(args)
    job.run()
    tag = job_tag(args.fp, args.kind, args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(job.rows).to_csv(OUT_DIR / f"{tag}.csv", index=False)
    meta = {**job.meta, "wall_s": time.perf_counter() - t0, "hardware": hardware_info(), "argv": sys.argv}
    (OUT_DIR / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    log(f"done {tag} in {meta['wall_s']:.0f}s")


def collect() -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(OUT_DIR.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(cfg.RESULTS_DIR / "main.csv", index=False)
    print(f"collected {len(frames)} jobs, {len(df)} rows -> results/main.csv")
    return df


def run_all(args: argparse.Namespace) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fps = args.fps.split(",")
    kinds = args.kinds.split(",")
    passthrough = ["--devices", args.devices, "--n", str(args.n)]
    for opt in ("d", "methods"):
        if getattr(args, opt):
            passthrough += [f"--{opt}", getattr(args, opt)]

    def cmd(fp: str, kind: str, seed: int) -> tuple[str, list[str]]:
        tag = job_tag(fp, kind, seed)
        return tag, [sys.executable, __file__, "job", "--fp", fp, "--kind", kind, "--seed", str(seed), *passthrough]

    def launch(tag: str, argv: list[str], threads: int | None) -> int:
        if (OUT_DIR / f"{tag}.csv").exists() and not args.force:
            log(f"skip {tag} (done)")
            return 0
        env = None
        if threads is not None:
            import os

            env = {**os.environ, **{v: str(threads) for v in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
            argv = [*argv, "--threads", str(threads)]
        log(f"start {tag}")
        with open(LOG_DIR / f"{tag}.log", "w") as f:
            rc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        log(f"{'done' if rc == 0 else f'FAILED (rc={rc})'} {tag}")
        return rc

    # Build the cache (fingerprints) once, before any parallelism.
    for fp in fps:
        data.load_zinc(fp)
    # Phase 1: timing jobs, alone on the machine.
    for fp in fps:
        for kind in kinds:
            launch(*cmd(fp, kind, cfg.TIMING_SEED), threads=None)
    # Phase 2: everything else, in parallel. Longest (giant count) first.
    order = sorted(
        [(fp, kind, s) for fp in fps for kind in kinds for s in range(args.seeds) if s != cfg.TIMING_SEED],
        key=lambda j: (j[0] != "giant", j[1] != "count", j[2]),
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        rcs = list(pool.map(lambda j: launch(*cmd(*j), threads=1), order))
    if any(rcs):
        log(f"{sum(r != 0 for r in rcs)} jobs failed; see logs/main/")
    collect()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["all", "job", "collect"])
    p.add_argument("--fp", choices=cfg.FINGERPRINTS)
    p.add_argument("--kind", choices=cfg.KINDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", default=",".join(cfg.FINGERPRINTS))
    p.add_argument("--kinds", default=",".join(cfg.KINDS))
    p.add_argument("--seeds", type=int, default=cfg.N_SEEDS_ACCURACY)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--devices", default="cpu,mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n", type=int, default=cfg.N_EVAL)
    p.add_argument("--d", help="comma-separated subset of d values (quick checks)")
    p.add_argument("--methods", help="comma-separated subset of methods (quick checks)")
    p.add_argument("--threads", type=int)
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.threads:
        set_threads(args.threads)
    if args.command == "job":
        run_job(args)
    elif args.command == "collect":
        collect()
    else:
        run_all(args)


if __name__ == "__main__":
    main()
