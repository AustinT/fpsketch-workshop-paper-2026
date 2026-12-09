"""Accuracy metrics of one estimated similarity matrix (one method, d, seed).

Every metric is computed per seed; figures then report the mean over seeds
and the seed-to-seed spread. Errors are never pooled across seeds. Pair
metrics use the n(n-1)/2 distinct pairs (i < j); matrix metrics use the full
symmetric matrix.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

QUANTILES = (0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999)
ABS_QUANTILES = (0.9999,)


@lru_cache(maxsize=4)
def upper_mask(n: int) -> np.ndarray:
    return np.triu(np.ones((n, n), dtype=bool), k=1)


def _sym_op(M: np.ndarray) -> LinearOperator:
    return LinearOperator(M.shape, matvec=lambda v: M @ v, dtype=M.dtype)


def _eig(M: np.ndarray, which: str) -> float:
    """One extremal eigenvalue by Lanczos. Only used for the largest
    magnitude ("LM"), which converges quickly; NaN if it does not converge."""
    try:
        return float(eigsh(_sym_op(M), k=1, which=which, tol=1e-4, ncv=32, maxiter=3000,
                           return_eigenvectors=False)[0])
    except ArpackNoConvergence:
        return float("nan")


def min_eigenvalue(M: np.ndarray) -> float:
    """Smallest eigenvalue of the symmetrised matrix, by dense LAPACK
    (Lanczos for the smallest eigenvalue converges far too slowly here)."""
    from scipy.linalg import eigvalsh

    S = ((M + M.T) / 2).astype(np.float64)
    return float(eigvalsh(S, subset_by_index=[0, 0], overwrite_a=True, check_finite=False)[0])


def spectral_norm(M: np.ndarray) -> float:
    return abs(_eig(M, "LM"))


def pair_values(M: np.ndarray) -> np.ndarray:
    return M[upper_mask(M.shape[0])]


def error_metrics(
    est: np.ndarray,
    T: np.ndarray,
    T_pairs: np.ndarray,
    T_norm: float,
    matrix: bool = True,
    min_eig: bool = False,
) -> dict[str, float]:
    """`est`, `T`: (n, n) estimate and exact T_MM. `T_pairs` = pair_values(T)
    and `T_norm` = spectral_norm(T), precomputed once per dataset.
    With matrix=False the (slower) spectral norms are skipped; min_eig=True
    adds the smallest eigenvalue of `est` (a dense O(n^3) computation).
    """
    est = np.asarray(est, dtype=np.float32)
    err = pair_values(est).astype(np.float64) - T_pairs
    mean = float(err.mean())
    out: dict[str, float] = {
        "mean_err": mean,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "sd_err": float(err.std()),
        "mae": float(np.abs(err).mean()),
        "max_abs_err": float(np.abs(err).max()),
    }
    for q, v in zip(QUANTILES, np.quantile(err, QUANTILES)):
        out[f"q{q * 100:g}_err"] = float(v)
    for q, v in zip(ABS_QUANTILES, np.quantile(np.abs(err), ABS_QUANTILES)):
        out[f"q{q * 100:g}_abs_err"] = float(v)
    # Best affine fit est ~ alpha + beta * T over pairs: a constant offset or
    # rescaling is absorbed by e.g. a GP's mean and amplitude.
    beta, alpha = np.polyfit(T_pairs, pair_values(est), 1)
    out["affine_alpha"], out["affine_beta"] = float(alpha), float(beta)
    resid = err + T_pairs - (alpha + beta * T_pairs)
    out["affine_rmse"] = float(np.sqrt(np.mean(resid**2)))
    if matrix:
        Ts = T.astype(np.float32)
        E = est - Ts
        E = (E + E.T) / 2  # MinHash/S-B estimates are symmetric anyway
        out["spec_rel"] = spectral_norm(E) / T_norm
        out["spec_rel_affine"] = spectral_norm(E - np.float32(alpha) - np.float32(beta - 1) * Ts) / T_norm
    if min_eig:
        out["min_eig"] = min_eigenvalue(est)
    return out
