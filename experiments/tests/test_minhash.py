"""MinHash encoder checks: the numba kernel against a plain numpy version.

Run from experiments/:  uv run python -m tests.test_minhash   (or pytest)
"""

from __future__ import annotations

import numpy as np
import torch

from fpx import data
from fpx.hashing import U32, fold32, mix32, subkeys, unary_keys
from fpx.methods import METHODS, enc_minhash, minhash_prefix_counts, sim_minhash, trf_from_sig

CPU = torch.device("cpu")


def enc_minhash_numpy(coo: data.COO, k: int, seed: int) -> np.ndarray:
    """Reference: the same signature with (rungs, k) numpy temporaries."""
    rows, keys = unary_keys(coo.rows, coo.ids, coo.counts)
    h = mix32(fold32(keys)[:, None] ^ fold32(subkeys(seed, k, b"minhash"))[None, :])
    return np.minimum.reduceat(h, np.searchsorted(rows, np.arange(coo.n)), axis=0).astype(U32)


def _sample(fp: str, n: int) -> data.COO:
    return data.take(data.load_zinc(fp)["eval"], np.arange(n))


def test_matches_numpy_reference():
    for fp in ("ecfp4", "giant"):
        coo = _sample(fp, 40)
        for kind in ("count", "binary"):
            c = coo.as_kind(kind)
            for seed in (0, 7):
                assert np.array_equal(enc_minhash(c, 96, seed), enc_minhash_numpy(c, 96, seed)), (fp, kind, seed)


def test_prefix_consistent():
    coo = _sample("ecfp4", 50)
    assert np.array_equal(enc_minhash(coo, 256, 3)[:, :64], enc_minhash(coo, 64, 3))


def test_similarity_paths():
    coo = _sample("ecfp4", 60)
    m = METHODS["minhash"]
    sig = m.encode(coo, 128, 1, {})
    assert sig.dtype == np.uint32
    S = m.similarity(sig, CPU).numpy()
    direct = (sig[:, None, :] == sig[None, :, :]).mean(-1)
    assert np.allclose(S, direct)
    counts = minhash_prefix_counts(m.tensor(sig, CPU), [32, 128])
    assert np.allclose(counts[128].numpy() / 128, direct)
    assert np.allclose(counts[32].numpy() / 32, sim_minhash(m.tensor(sig[:, :32], CPU)).numpy())
    F = trf_from_sig(sig, 1)
    assert F.dtype == np.float32 and np.allclose(np.abs(F), 1 / np.sqrt(128))


def test_estimates_tanimoto():
    coo = _sample("giant", 200)
    T = data.exact_tmm(coo)
    iu = np.triu_indices(coo.n, 1)
    est = METHODS["minhash"].similarity(enc_minhash(coo, 2048, 0), CPU).numpy()
    err = est[iu] - T[iu]
    assert abs(err.mean()) < 3e-3 and np.sqrt((err**2).mean()) < 0.02


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
