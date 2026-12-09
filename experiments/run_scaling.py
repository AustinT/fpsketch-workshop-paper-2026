"""Appendix D.4 (c): how run time scales with the number of molecules n.

Giant count fingerprint, d = K = 1024, seed 0, n = the first 500 ... 5000 eval
molecules (the only experiment with n != 5000). Times every method's encode
and similarity step (on every device in --devices) and exact T_MM (sparse
unary matmul, scipy, single-threaded). Timing only: accuracy does not depend
on n (it is an average over pairs), see results/main.csv.

Run on an otherwise idle machine. Writes results/scaling.csv.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import torch

from fpx import config as cfg
from fpx import data
from fpx.methods import METHODS, SortSlice, trf_from_sig
from fpx.timing import hardware_info, time_it, time_similarity

N_VALUES = (500, 1000, 2000, 3000, 4000, 5000)
D = 1024
FP, KIND = "giant", "count"
METHOD_KEYS = ("fpsketch", "fold_tmm", "fold_tdot", "sortslice_tmm", "minhash", "icws", "trf")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--devices", default="cpu,mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--n", default=",".join(map(str, N_VALUES)))
    p.add_argument("--methods", default=",".join(METHOD_KEYS))
    args = p.parse_args()
    devices = [torch.device(d) for d in args.devices.split(",")]
    z = data.load_zinc(FP)
    ctx = {"kind": KIND, "sortslice": SortSlice(z["fit"], D)}
    rows = []
    for n in map(int, args.n.split(",")):
        coo = z["eval"].head(n)
        t, _ = time_it(lambda: data.exact_mins(coo))
        rows.append({"n": n, "method": "exact", "encode_s": 0.0, "sim_s_cpu": t, "sim_impl_cpu": "sparse-unary-matmul"})
        print(f"n={n} exact {t:.3f}s", flush=True)
        sig = None
        for key in args.methods.split(","):
            m = METHODS[key]
            if key == "trf":
                # TRF is encoded from the MinHash signature: its encode time
                # is the MinHash encode plus the sign step.
                t_mh = next(r["encode_s"] for r in rows if r["n"] == n and r["method"] == "minhash")
                t_s, rep = time_it(lambda: trf_from_sig(sig, 0))
                t_enc = t_mh + t_s
            else:
                t_enc, rep = time_it(lambda: m.encode(coo, D, 0, ctx))
            if key == "minhash":
                sig = rep
            sim_s, impl, _ = time_similarity(m, rep, devices)
            row = {"n": n, "method": key, "encode_s": t_enc}
            for dev in devices:
                row[f"sim_s_{dev.type}"], row[f"sim_impl_{dev.type}"] = sim_s[dev.type], impl[dev.type]
            rows.append(row)
            print(f"n={n} {key:>14} enc {t_enc:.4f}s sim {sim_s}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS_DIR / "scaling.csv", index=False)
    (cfg.RESULTS_DIR / "scaling.json").write_text(json.dumps({"d": D, "fp": FP, "hardware": hardware_info()}, indent=1))
    print(df.to_string())


if __name__ == "__main__":
    main()
