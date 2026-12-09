"""Every compression method, as an encoder plus a similarity kernel.

Each method has two steps, which are timed separately:

  encode      COO arrays -> representation. CPU, single-threaded: numpy,
              except MinHash's inner loop (numba, see `enc_minhash`).
  similarity  representation(s) -> similarity matrix. torch, on a device
              (cpu or mps). Includes moving the representation to the device.

fpsketch is the official `fpsketch` package (`fpsketch.encode_coo`). The
baselines are our re-implementations, written to be as fast as we could make
them, with every random variable a hash (see `hashing.py`):

  fold      folding: column = h(feature) mod d, counts summed (binary: OR)
  sortslice Sort & Slice (Dablander et al. 2024): keep the d features present
            in the most fit-set molecules
  minhash   K-permutation MinHash on the unary encoding: column j is the min
            over a molecule's rungs of mix32(rung key ^ subkey_j), 32-bit
            (see `hashing.mix32`). Exact for integer counts, since T_MM is the
            Jaccard index of the unary sets.
  icws      Ioffe (2010) improved consistent weighted sampling, with r, c,
            beta hashed from (feature, column) instead of pre-drawn
  trf       Tanimoto random features (Tripp et al. 2023) on the MinHash
            samples: feature j = random sign of sample j / sqrt(K)
  sb        folding + the Swamidass & Baldi (2007) correction (binary only)

Similarity kernels never form an (n, n, d) tensor: they work in row (or
column) blocks of at most `config.BLOCK_BYTES`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import gcd
from functools import reduce

import fpsketch
import numba
import numpy as np
import torch

from . import config as cfg
from .data import COO
from .hashing import (GAMMA, LOWBIAS32_C1, LOWBIAS32_C2, U32, U64, fold32, sign_bit, splitmix, subkeys,
                      unary_keys)

EPS = 1e-12

# ---------------------------------------------------------------------------
# Encoders (numpy, CPU)
# ---------------------------------------------------------------------------


def enc_fpsketch(coo: COO, d: int, seed: int, m: int = cfg.DEFAULT_M) -> np.ndarray:
    return fpsketch.encode_coo(coo, d, num_blocks=m, seed=seed)


def enc_fold(coo: COO, d: int, seed: int, binary: bool = False) -> np.ndarray:
    key = subkeys(seed, 1, b"fold")[0]
    col = (splitmix(splitmix(coo.ids) ^ key) % U64(d)).astype(np.intp)
    out = np.bincount(coo.rows * d + col, weights=coo.counts, minlength=coo.n * d)
    out = out.reshape(coo.n, d).astype(np.float32)
    return np.minimum(out, 1.0) if binary else out


class SortSlice:
    """Fit once on the fit set; slicing to d is a prefix of the same ranking."""

    def __init__(self, fit: COO, max_d: int = cfg.K_MAX) -> None:
        uniq, df = np.unique(fit.ids, return_counts=True)  # one entry per (mol, feature)
        order = np.argsort(-df, kind="stable")[:max_d]
        by_id = np.argsort(uniq[order])
        self.vocab = uniq[order][by_id]
        self.rank = np.arange(len(order))[by_id]

    def encode(self, coo: COO, d: int) -> np.ndarray:
        pos = np.minimum(np.searchsorted(self.vocab, coo.ids), len(self.vocab) - 1)
        rank = self.rank[pos]
        hit = (self.vocab[pos] == coo.ids) & (rank < d)
        out = np.zeros((coo.n, d), dtype=np.float32)
        out[coo.rows[hit], rank[hit]] = coo.counts[hit]
        return out


def _col_chunk(n_elems: int, k: int) -> int:
    """Columns per chunk so that an (n_elems, chunk) uint64 array fits BLOCK_BYTES / 4."""
    return max(1, min(k, cfg.BLOCK_BYTES // 4 // (8 * max(n_elems, 1))))


@numba.njit(inline="always")
def _mix32(x):
    x = U32(x ^ (x >> U32(16)))
    x = U32(x * LOWBIAS32_C1)
    x = U32(x ^ (x >> U32(15)))
    x = U32(x * LOWBIAS32_C2)
    return U32(x ^ (x >> U32(16)))


# Compiled eagerly (explicit signature) and cached, so no JIT time is ever
# inside a timed region. Single-threaded, like every other encoder.
@numba.njit("void(uint32[::1], int64[::1], uint32[::1], uint32[:, ::1])", cache=True)
def _minhash32_kernel(keys, bounds, sub, out):
    n, k = out.shape
    for r in range(n):
        acc = out[r]
        acc[:] = U32(0xFFFFFFFF)
        for e in range(bounds[r], bounds[r + 1]):
            x = keys[e]
            for j in range(k):  # vectorized by LLVM (32-bit lanes)
                acc[j] = min(acc[j], _mix32(U32(x ^ sub[j])))


def enc_minhash(coo: COO, k: int, seed: int) -> np.ndarray:
    """(n, k) uint32 K-permutation MinHash signature of the unary encoding:
    sig[i, j] = min over molecule i's rungs of mix32(fold32(rung key) ^
    fold32(subkey_j)). The first k' columns of a k-column signature are the
    k'-column signature. A fused numba loop (no (rungs, k) temporaries);
    `tests/test_minhash.py` checks it against a plain numpy version.
    """
    rows, keys = unary_keys(coo.rows, coo.ids, coo.counts)
    bounds = np.searchsorted(rows, np.arange(coo.n + 1)).astype(np.int64)
    sig = np.empty((coo.n, k), dtype=U32)
    _minhash32_kernel(fold32(keys), bounds, fold32(subkeys(seed, k, b"minhash")), sig)
    return sig


_INV_2_32 = np.float32(2.0**-32)


def _u32_pair(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two uniform(0, 1) float32s (never 0) from the halves of a 64-bit hash."""
    hi = (h >> U64(32)).astype(np.float32)
    lo = (h & U64(0xFFFFFFFF)).astype(np.float32)
    return (hi + 0.5) * _INV_2_32, (lo + 0.5) * _INV_2_32


def _float_sort_key(f: np.ndarray) -> np.ndarray:
    """float32 -> uint32 with the same order."""
    i = f.view(np.uint32)
    return np.where(i >> 31, ~i, i | np.uint32(0x80000000))


def enc_icws(coo: COO, k: int, seed: int) -> np.ndarray:
    """(n, k) uint64 ICWS signature (Ioffe 2010). r, c ~ Gamma(2, 1) and
    beta ~ U(0, 1) for each (feature, column) are five uniforms taken from
    three hashes of (splitmix(feature id), column subkey). The sample id is
    hash(feature, t). Prefix-consistent in k, like `enc_minhash`.
    """
    sub = subkeys(seed, 3 * k, b"icws")  # interleaved, so prefix-consistent
    fh = splitmix(coo.ids)[:, None]
    log_w = np.log(coo.counts.astype(np.float32))[:, None]
    starts = coo.seg_starts()
    entry = np.arange(len(fh), dtype=U64)[:, None]
    sig = np.empty((coo.n, k), dtype=U64)
    w = _col_chunk(4 * len(fh), k)  # several float32/uint64 temporaries per element
    for k0 in range(0, k, w):
        k1 = min(k0 + w, k)
        s = sub[3 * k0 : 3 * k1].reshape(k1 - k0, 3)
        u1, u2 = _u32_pair(splitmix(fh ^ s[:, 0]))
        u3, u4 = _u32_pair(splitmix(fh ^ s[:, 1]))
        beta, _ = _u32_pair(splitmix(fh ^ s[:, 2]))
        r = -np.log(u1 * u2)
        log_c = np.log(-np.log(u3 * u4))
        t = np.floor(log_w / r + beta)
        log_a = log_c - r * (t - beta + 1.0)
        # Per-molecule argmin in one reduction: pack (sortable log_a, entry).
        packed = (_float_sort_key(log_a).astype(U64) << U64(32)) | entry
        best = (np.minimum.reduceat(packed, starts, axis=0) & U64(0xFFFFFFFF)).astype(np.intp)
        t_best = np.take_along_axis(t, best, axis=0).astype(np.int64).astype(U64)
        with np.errstate(over="ignore"):
            sig[:, k0:k1] = splitmix(fh[best, 0] + t_best * GAMMA)
    return sig


def trf_from_sig(sig: np.ndarray, seed: int) -> np.ndarray:
    """Tanimoto random features from a MinHash signature: feature j is a
    hash-derived +-1 of sample j, over sqrt(K). (A hash replaces the original
    code's random table modulo 4096, so there is no 1/4096 collision bias.)
    """
    k = sig.shape[1]
    keys = subkeys(seed, k, b"trf")
    return sign_bit(splitmix(sig.astype(U64) ^ keys)) / np.float32(np.sqrt(k))


# ---------------------------------------------------------------------------
# Similarity kernels (torch). A is (n, d); B is (n', d) or None (= A).
# ---------------------------------------------------------------------------


def to_device(a: np.ndarray, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    return t.to(device)


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _rows_per_block(per_row_bytes: int, n: int) -> int:
    return max(1, min(n, cfg.BLOCK_BYTES // max(per_row_bytes, 1)))


def _tanimoto(inner: torch.Tensor, na: torch.Tensor, nb: torch.Tensor) -> torch.Tensor:
    return inner / (na[:, None] + nb[None, :] - inner).clamp_min(EPS)


def sim_tdot(A: torch.Tensor, B: torch.Tensor | None = None) -> torch.Tensor:
    """T_dot(x, y) = <x, y> / (|x|^2 + |y|^2 - <x, y>): one matmul."""
    B = A if B is None else B
    return _tanimoto(A @ B.T, (A * A).sum(1), (B * B).sum(1))


def sim_dot(A: torch.Tensor, B: torch.Tensor | None = None) -> torch.Tensor:
    return A @ (A if B is None else B).T


def sim_tmm_thermometer(A: torch.Tensor, B: torch.Tensor | None = None) -> torch.Tensor:
    """Exact T_MM of non-negative integer rows via matmuls of the explicit
    unary ("thermometer") encoding of the d columns: column j becomes
    max_j indicator columns [x_j > l]. Processed in column blocks.
    """
    B_ = A if B is None else B
    m = torch.maximum(A.amax(0), B_.amax(0)).to(torch.int64).cpu()
    # Split the d columns into blocks whose total width fits the budget.
    rows = A.shape[0] + B_.shape[0]
    budget = max(1, cfg.BLOCK_BYTES // (4 * rows))
    mins = torch.zeros(A.shape[0], B_.shape[0], device=A.device, dtype=torch.float32)
    widths = m.numpy()
    j0 = 0
    while j0 < len(widths):
        j1, tot = j0, 0
        while j1 < len(widths) and (tot + widths[j1] <= budget or j1 == j0):
            tot += widths[j1]
            j1 += 1
        mj = m[j0:j1]
        col = torch.repeat_interleave(torch.arange(j0, j1), mj).to(A.device)
        level = (torch.arange(int(mj.sum())) - torch.repeat_interleave(torch.cumsum(mj, 0) - mj, mj))
        level = level.to(A.device, A.dtype)
        UA = (A[:, col] > level).to(torch.float32)
        UB = UA if B is None else (B_[:, col] > level).to(torch.float32)
        mins += UA @ UB.T
        j0 = j1
    return _tanimoto(mins, A.sum(1), B_.sum(1))


def sim_tmm_blocked_min(A: torch.Tensor, B: torch.Tensor | None = None) -> torch.Tensor:
    """Exact T_MM of non-negative rows: elementwise min, reduced, in row blocks."""
    B_ = A if B is None else B
    n, d = A.shape
    mins = torch.empty(n, B_.shape[0], device=A.device, dtype=A.dtype)
    b = _rows_per_block(B_.shape[0] * d * A.element_size(), n)
    for i in range(0, n, b):
        mins[i : i + b] = torch.minimum(A[i : i + b, None, :], B_[None, :, :]).sum(-1)
    return _tanimoto(mins, A.sum(1), B_.sum(1))


def sim_minhash(SA: torch.Tensor, SB: torch.Tensor | None = None) -> torch.Tensor:
    """Fraction of equal signature entries (MinHash: int32 views of the
    32-bit samples; ICWS: int64), in row blocks of a (b, n', K) bool comparison.
    """
    SB = SA if SB is None else SB
    n, k = SA.shape
    counts = torch.empty(n, SB.shape[0], device=SA.device, dtype=torch.int32)
    b = _rows_per_block(2 * SB.shape[0] * k, n)  # the bool block, plus slack
    for i in range(0, n, b):
        counts[i : i + b] = (SA[i : i + b, None, :] == SB[None, :, :]).sum(-1, dtype=torch.int32)
    return counts.to(torch.float32) / k


def minhash_prefix_counts(S: torch.Tensor, ks: list[int]) -> dict[int, torch.Tensor]:
    """Match counts on every prefix length in `ks` at once, in one pass over
    max(ks) columns (the prefix trick). Returns {k: (n, n) int16 counts}.
    """
    n, kmax = S.shape[0], max(ks)
    g = reduce(gcd, ks)
    out = {k: torch.empty(n, n, dtype=torch.int16) for k in ks}
    idx = torch.tensor([k // g - 1 for k in ks], device=S.device)
    b = _rows_per_block(2 * n * kmax, n)
    Sm = S[:, :kmax]
    for i in range(0, n, b):
        eq = Sm[i : i + b, None, :] == Sm[None, :, :]
        seg = eq.view(eq.shape[0], n, kmax // g, g).sum(-1, dtype=torch.int32)
        cum = seg.cumsum(-1)[..., idx].to(torch.int16).cpu()
        for j, k in enumerate(ks):
            out[k][i : i + b] = cum[..., j]
    return out


def sim_sb(A: torch.Tensor, B: torch.Tensor | None = None, clip: bool = True) -> torch.Tensor:
    """Swamidass & Baldi (2007) corrected Tanimoto on OR-folded binary
    fingerprints (eqs. 17-20, large-N* limit): A* = -N log(1 - A/N) for A, B
    and the union, intersection by inclusion-exclusion (clipped at 0).
    """
    B_ = A if B is None else B
    N = A.shape[1]
    inter = A @ B_.T
    a = A.sum(1)[:, None]
    b = B_.sum(1)[None, :]
    union = a + b - inter
    cap = 1.0 - 0.5 / N  # a completely full folded fp has an unbounded estimate
    lfa = torch.log1p(-(a / N).clamp(max=cap))
    lfb = torch.log1p(-(b / N).clamp(max=cap))
    lfu = torch.log1p(-(union / N).clamp(max=cap))
    inter_s = N * (lfu - lfa - lfb)
    if clip:
        inter_s = inter_s.clamp_min(0.0)
    union_s = -N * lfa - N * lfb - inter_s
    return inter_s / union_s.clamp_min(EPS)


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

SimFn = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class Method:
    """A compression method. `encode(coo, d, seed, ctx)` returns a numpy
    representation; `sims` maps implementation name -> similarity kernel,
    first entry the default. `to_tensor` says how the representation goes to
    the device.
    """

    key: str
    label: str
    kinds: tuple[str, ...]
    encode: Callable[[COO, int, int, dict], np.ndarray]
    sims: dict[str, SimFn]
    dtype: torch.dtype = torch.float32
    seeded: bool = True
    signature: bool = False  # MinHash-style: prefix trick applies
    gpu_friendly: bool = True  # the "GPU-friendly" column of Table 1
    m: int | None = None  # fpsketch blocks
    extra: dict = field(default_factory=dict)

    def tensor(self, rep: np.ndarray, device: torch.device) -> torch.Tensor:
        if self.dtype in (torch.int64, torch.int32):  # signatures: reinterpret the unsigned bits
            return to_device(rep.view(np.int64 if self.dtype == torch.int64 else np.int32), device)
        return to_device(rep, device, self.dtype)

    def similarity(self, rep, device, impl: str | None = None, rep_b=None) -> torch.Tensor:
        fn = self.sims[impl or next(iter(self.sims))]
        A = self.tensor(rep, device)
        return fn(A, None if rep_b is None else self.tensor(rep_b, device))


def _fpsketch(m: int) -> Method:
    key = "fpsketch" if m == cfg.DEFAULT_M else f"fpsketch_m{m}"
    label = "fpsketch" if m == cfg.DEFAULT_M else f"fpsketch ($m={m}$)"
    return Method(
        key, label, ("count", "binary"),
        lambda coo, d, s, ctx, m=m: enc_fpsketch(coo, d, s, m),
        {"matmul": sim_tdot}, m=m,
    )


_TMM_SIMS = {"thermometer-matmul": sim_tmm_thermometer, "blocked-min": sim_tmm_blocked_min}

METHODS: dict[str, Method] = {
    m.key: m
    for m in [
        _fpsketch(cfg.DEFAULT_M),
        Method(
            "fold_tmm", "Folding + $T$", ("count", "binary"),
            lambda coo, d, s, ctx: enc_fold(coo, d, s, binary=ctx.get("kind") == "binary"),
            _TMM_SIMS, gpu_friendly=False,
        ),
        Method(
            "fold_tdot", r"Folding + $T_{\mathrm{dot}}$", ("count",),
            lambda coo, d, s, ctx: enc_fold(coo, d, s), {"matmul": sim_tdot},
        ),
        Method(
            "sortslice_tmm", "Sort \\& Slice + $T$", ("count", "binary"),
            lambda coo, d, s, ctx: ctx["sortslice"].encode(coo, d), _TMM_SIMS,
            seeded=False, gpu_friendly=False,
        ),
        Method(
            "minhash", "MinHash", ("count", "binary"),
            lambda coo, k, s, ctx: enc_minhash(coo, k, s), {"blocked-eq": sim_minhash},
            dtype=torch.int32, signature=True, gpu_friendly=False,
        ),
        Method(
            "icws", "ICWS", ("count",),
            lambda coo, k, s, ctx: enc_icws(coo, k, s), {"blocked-eq": sim_minhash},
            dtype=torch.int64, signature=True, gpu_friendly=False,
        ),
        Method(
            # Encoded from a MinHash signature (see `encode_trf`); the encode
            # time recorded for TRF includes the MinHash encode.
            "trf", "TRF", ("count", "binary"),
            lambda coo, k, s, ctx: trf_from_sig(enc_minhash(coo, k, s), s), {"matmul": sim_dot},
        ),
        Method(
            "sb", "Folding + S--B", ("binary",),
            lambda coo, d, s, ctx: enc_fold(coo, d, s, binary=True),
            {"matmul": lambda A, B=None: sim_sb(A, B, clip=True)},
        ),
        Method(
            "sb_noclip", "Folding + S--B (no clip)", ("binary",),
            lambda coo, d, s, ctx: enc_fold(coo, d, s, binary=True),
            {"matmul": lambda A, B=None: sim_sb(A, B, clip=False)},
        ),
        *[_fpsketch(m) for m in cfg.M_VALUES if m != cfg.DEFAULT_M],
    ]
}

EXACT_LABEL = "Exact $T$"
# Methods compared in the main figures (the others are appendix variants).
MAIN_METHODS = ("fpsketch", "fold_tmm", "fold_tdot", "sortslice_tmm", "minhash", "icws", "trf", "sb")


def similarities(
    method: Method,
    coo: COO,
    ds: list[int],
    seed: int,
    ctx: dict,
    n_a: int | None = None,
    device: torch.device = torch.device("cpu"),
):
    """Yield (d, estimate) for every d in `ds`, as float64 numpy arrays.

    All molecules are encoded together (one seed). With `n_a`, the estimate is
    the cross similarity rows [:n_a] x rows [n_a:]; otherwise all x all.
    MinHash-type methods (and TRF) encode max(ds) once and use prefixes.
    """
    split = (lambda r: (r[:n_a], r[n_a:])) if n_a is not None else (lambda r: (r, None))
    if method.signature or method.key == "trf":
        sig = enc_minhash(coo, max(ds), seed) if method.key == "trf" else method.encode(coo, max(ds), seed, ctx)
        for d in ds:
            rep = trf_from_sig(sig[:, :d], seed) if method.key == "trf" else sig[:, :d]
            a, b = split(rep)
            yield d, method.similarity(a, device, rep_b=b).cpu().numpy().astype(np.float64)
        return
    for d in ds:
        a, b = split(method.encode(coo, d, seed, ctx))
        yield d, method.similarity(a, device, rep_b=b).cpu().numpy().astype(np.float64)
