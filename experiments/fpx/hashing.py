"""Vectorized hashing, the same scheme fpsketch uses.

All baselines draw their randomness from hashes instead of pre-drawn tables:
a feature (or a unary rung) has a 64-bit key, a method draws per-seed
"subkeys", and a random variable is splitmix64(key ^ subkey). Nothing has size
O(D * K), and subkeys come from an extendable-output hash (SHAKE-256), so the
first K subkeys are the same whatever total number is requested. That is what
makes a K-column MinHash signature an exact prefix of the K_MAX-column one.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
from fpsketch._splitmix import GAMMA, _splitmix64_hash

U64 = np.uint64
U32 = np.uint32
splitmix = _splitmix64_hash  # fpsketch's own implementation

# lowbias32 (C. Wellons, hash-prospector): a 32-bit finalizer with the same
# xorshift-multiply structure as splitmix64's. Used by MinHash, whose K hashes
# per unary rung dominate its cost: 32-bit multiplies vectorize (NEON has no
# 64-bit vector multiply). 32-bit sample values add accidental-tie and key-fold
# collisions with probability ~1e-7 per pair, far below MinHash's sampling error.
LOWBIAS32_C1 = U32(0x7FEB352D)
LOWBIAS32_C2 = U32(0x846CA68B)


def fold32(x: np.ndarray) -> np.ndarray:
    """uint64 -> uint32 by xoring the two halves."""
    return (x ^ (x >> U64(32))).astype(U32)


def mix32(x: np.ndarray) -> np.ndarray:
    """lowbias32 on a uint32 array (numpy reference of the numba kernel)."""
    with np.errstate(over="ignore"):
        x = x ^ (x >> U32(16))
        x = x * LOWBIAS32_C1
        x = x ^ (x >> U32(15))
        x = x * LOWBIAS32_C2
        return x ^ (x >> U32(16))


def subkeys(seed: int, n: int, tag: bytes) -> np.ndarray:
    """`n` uint64 subkeys for (method `tag`, `seed`). Prefix-consistent in `n`."""
    digest = hashlib.shake_256(tag + struct.pack("<q", seed)).digest(8 * n)
    return np.frombuffer(digest, dtype="<u8").astype(U64)


def unary_keys(rows: np.ndarray, ids: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fpsketch's rung keys: splitmix(id) + level * GAMMA, one per unit of
    count mass (level = 0 .. count - 1). Returns `(rows, keys)`, rows sorted.
    """
    out_rows = np.repeat(rows, counts)
    out_ids = np.repeat(ids, counts)
    run_starts = np.repeat(np.cumsum(counts) - counts, counts)
    levels = (np.arange(len(out_rows)) - run_starts).astype(U64)
    with np.errstate(over="ignore"):
        return out_rows, splitmix(out_ids) + levels * GAMMA


def sign_bit(h: np.ndarray) -> np.ndarray:
    """+-1.0 (float32) from the top bit of a 64-bit hash."""
    return (2.0 * (h >> U64(63)).astype(np.float32) - 1.0).astype(np.float32)
