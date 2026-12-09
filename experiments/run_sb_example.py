"""Appendix D.9: explicit counterexamples showing the Swamidass & Baldi
corrected Tanimoto is not a PSD kernel. (The smallest eigenvalue of the S-B
Gram matrix on ZINC, vs d, is the `min_eig` column of results/main.csv.)

  unclipped  5 bit vectors in N = 100 bits whose empty-bin sets overlap
             pairwise in exactly one bin: every off-diagonal is negative
  clipped    6 bit vectors in N = 8 bits (found by a random local search)

Writes results/sb_example.csv (the vectors, the S-B matrices and their
eigenvalues) and prints them as tables.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import torch

from fpx import config as cfg
from fpx.methods import sim_sb

CLIPPED_EXAMPLE = ["10101010", "10011100", "10101011", "10011101", "10011110", "10011111"]


def unclipped_example() -> np.ndarray:
    n_bits, private = 100, 16
    pairs = list(itertools.combinations(range(5), 2))
    empty = np.zeros((5, n_bits))
    for b, (i, j) in enumerate(pairs):
        empty[i, b] = empty[j, b] = 1
    start = len(pairs)
    for i in range(5):
        empty[i, start + i * private : start + (i + 1) * private] = 1
    return 1.0 - empty


def main() -> None:
    examples = {
        "clipped": (np.array([[int(c) for c in s] for s in CLIPPED_EXAMPLE], dtype=float), True),
        "unclipped": (unclipped_example(), False),
    }
    rows = []
    for name, (X, clip) in examples.items():
        S = sim_sb(torch.from_numpy(X), clip=clip).numpy()
        np.fill_diagonal(S, 1.0)  # S-B of a vector with itself is 1
        eig = np.linalg.eigvalsh(S)
        print(f"\n{name} example (N = {X.shape[1]} bits), on-bits per vector: {X.sum(1).astype(int).tolist()}")
        if X.shape[1] <= 16:
            print("vectors:", ["".join(str(int(v)) for v in row) for row in X])
        print(pd.DataFrame(S).round(4).to_string())
        print("eigenvalues:", np.round(eig, 5).tolist())
        for i in range(len(S)):
            rows.append({"example": name, "row": i, "bits": "".join(str(int(v)) for v in X[i]),
                         **{f"S_{j}": S[i, j] for j in range(len(S))}, "eigenvalue": eig[i]})
    pd.DataFrame(rows).to_csv(cfg.RESULTS_DIR / "sb_example.csv", index=False)


if __name__ == "__main__":
    main()
