"""Data: the ZINC split, RDKit fingerprints as COO arrays, the cache, exact T.

Every method starts from the same COO arrays (row, feature id, count), built
once per fingerprint and cached in `cache/`. RDKit fingerprinting and the
dict -> COO step are shared by all methods and excluded from method timings
(their times are stored in the cache and reported separately).
"""

from __future__ import annotations

import gzip
import random
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import config as cfg
from .hashing import U64, splitmix, subkeys

# ---------------------------------------------------------------------------
# Molecules
# ---------------------------------------------------------------------------


def zinc_split() -> dict[str, list[str]]:
    """Disjoint random subsets of ZINC250k: 'fit' (Sort & Slice vocabulary
    only), 'eval' (all accuracy and timing experiments) and 'extra'
    (retrieval queries).
    """
    with gzip.open(cfg.ZINC_PATH, "rt") as f:
        lines = [line.strip() for line in f if line.strip()]
    picked = random.Random(cfg.SPLIT_SEED).sample(lines, cfg.N_FIT + cfg.N_EVAL + cfg.N_EXTRA)
    return {
        "fit": picked[: cfg.N_FIT],
        "eval": picked[cfg.N_FIT : cfg.N_FIT + cfg.N_EVAL],
        "extra": picked[cfg.N_FIT + cfg.N_EVAL :],
    }


def parse(smiles: list[str]) -> list[Any]:
    from rdkit import Chem

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    bad = [s for s, m in zip(smiles, mols) if m is None]
    if bad:
        raise ValueError(f"{len(bad)} unparseable SMILES, e.g. {bad[0]!r}")
    return mols


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def generators(fp: str) -> dict[str, Any]:
    """RDKit count-fingerprint generators. "giant" concatenates several
    fingerprint types (feature ids are namespaced per component).
    """
    from rdkit.Chem import rdFingerprintGenerator as rfg

    if fp == "ecfp4":
        return {"ECFP4": rfg.GetMorganGenerator(radius=2)}
    if fp == "giant":
        return {
            "ECFP12": rfg.GetMorganGenerator(radius=6),
            "FCFP12": rfg.GetMorganGenerator(
                radius=6, atomInvariantsGenerator=rfg.GetMorganFeatureAtomInvGen()
            ),
            "Atom pair": rfg.GetAtomPairGenerator(),
            "Topological torsion": rfg.GetTopologicalTorsionGenerator(),
            "RDKit path (7)": rfg.GetRDKitFPGenerator(maxPath=7),
        }
    raise ValueError(fp)


@dataclass
class COO:
    """One entry per non-zero (molecule, feature). Rows are sorted and each
    row's entries are contiguous. `comp` is the index of the generator
    (component of the giant fingerprint) each entry came from.

    The `row`/`col`/`data`/`shape` properties are what `fpsketch.encode_coo`
    expects.
    """

    rows: np.ndarray  # int64
    ids: np.ndarray  # uint64
    counts: np.ndarray  # int64
    comp: np.ndarray  # int8
    n: int

    @property
    def row(self) -> np.ndarray:
        return self.rows

    @property
    def col(self) -> np.ndarray:
        return self.ids

    @property
    def data(self) -> np.ndarray:
        return self.counts

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, 0)

    def binary(self) -> COO:
        return replace(self, counts=np.ones_like(self.counts))

    def as_kind(self, kind: str) -> COO:
        return self.binary() if kind == "binary" else self

    def head(self, n: int) -> COO:
        """The first `n` molecules."""
        k = int(np.searchsorted(self.rows, n))
        return COO(self.rows[:k], self.ids[:k], self.counts[:k], self.comp[:k], n)

    def drop_features(self, ids: np.ndarray) -> COO:
        keep = ~np.isin(self.ids, ids)
        return COO(self.rows[keep], self.ids[keep], self.counts[keep], self.comp[keep], self.n)

    def mass(self) -> np.ndarray:
        """Total count per molecule (= size of the unary encoding)."""
        return np.bincount(self.rows, weights=self.counts, minlength=self.n).astype(np.int64)

    def nnz(self) -> np.ndarray:
        return np.bincount(self.rows, minlength=self.n)

    def seg_starts(self) -> np.ndarray:
        """Index of each row's first entry (every row must be non-empty)."""
        starts = np.searchsorted(self.rows, np.arange(self.n))
        if np.any(np.diff(np.r_[starts, len(self.rows)]) == 0):
            raise ValueError("empty fingerprint")
        return starts


def _component_salts(k: int) -> np.ndarray:
    return subkeys(0, k, b"giant-components")


def fingerprint_coo(mols: list[Any], fp: str) -> COO:
    """RDKit sparse count fingerprints -> COO. Feature ids of the giant
    fingerprint's components are namespaced with splitmix(id ^ salt_component)
    (a 64-bit hash, so ids of different components never coincide in practice).
    """
    gens = list(generators(fp).values())
    salts = _component_salts(len(gens))
    ids, counts, comps, lens = [], [], [], np.zeros(len(mols), dtype=np.int64)
    for i, mol in enumerate(mols):
        for c, gen in enumerate(gens):
            d = gen.GetSparseCountFingerprint(mol).GetNonzeroElements()
            ids.append(np.fromiter(d.keys(), dtype=U64, count=len(d)))
            counts.append(np.fromiter(d.values(), dtype=np.int64, count=len(d)))
            comps.append(np.full(len(d), c, dtype=np.int8))
            lens[i] += len(d)
    ids_a, comp_a = np.concatenate(ids), np.concatenate(comps)
    if fp != "ecfp4":
        ids_a = splitmix(ids_a ^ salts[comp_a])
    rows = np.repeat(np.arange(len(mols)), lens)
    return COO(rows, ids_a, np.concatenate(counts), comp_a, len(mols))


def _cache_path(fp: str):
    return cfg.CACHE_DIR / f"zinc_{fp}.npz"


def load_zinc(fp: str) -> dict[str, Any]:
    """{'fit': COO, 'eval': COO, 'extra': COO, 'smiles': {...}, 'rdkit_s': float}.
    Built on first use and cached. `rdkit_s` is the wall time to fingerprint
    the eval set and build its COO (a shared step, excluded from methods).
    """
    path = _cache_path(fp)
    split = zinc_split()
    if not path.exists():
        arrays: dict[str, Any] = {}
        for name, smiles in split.items():
            mols = parse(smiles)
            t0 = time.perf_counter()
            coo = fingerprint_coo(mols, fp)
            if name == "eval":
                arrays["rdkit_s"] = time.perf_counter() - t0
            for f in ("rows", "ids", "counts", "comp"):
                arrays[f"{name}_{f}"] = getattr(coo, f)
            arrays[f"{name}_n"] = coo.n
        np.savez(path, **arrays)
    z = np.load(path)
    out: dict[str, Any] = {"smiles": split, "rdkit_s": float(z["rdkit_s"])}
    for name in split:
        out[name] = COO(*(z[f"{name}_{f}"] for f in ("rows", "ids", "counts", "comp")), int(z[f"{name}_n"]))
    return out


def component_names(fp: str) -> list[str]:
    return list(generators(fp))


# ---------------------------------------------------------------------------
# Exact min-max Tanimoto
# ---------------------------------------------------------------------------


EXACT_BLOCK_ENTRIES = 5_000_000


def _unary_csr(coo: COO, vocab: np.ndarray, offset: np.ndarray, n_cols: int):
    """Explicit unary encoding as a sparse 0/1 CSR matrix: feature vocab[v]
    with count c sets columns offset[v] .. offset[v] + c - 1 (offset[v] is the
    start of v's block of max-count rungs). Rows of a COO are contiguous."""
    from scipy import sparse

    reps = coo.counts.astype(np.int64)
    run_starts = np.cumsum(reps) - reps
    base = offset[np.searchsorted(vocab, coo.ids)] - run_starts
    indices = (np.arange(int(reps.sum()), dtype=np.int64) + np.repeat(base, reps)).astype(np.int32)
    indptr = np.zeros(coo.n + 1, dtype=np.int64)
    np.cumsum(np.bincount(coo.rows, weights=reps, minlength=coo.n).astype(np.int64), out=indptr[1:])
    return sparse.csr_array((np.ones(len(indices), dtype=np.float32), indices, indptr), shape=(coo.n, n_cols))


def exact_mins(a: COO, b: COO | None = None) -> np.ndarray:
    """sum_i min(x_i, y_i) for every pair (rows of a) x (rows of b), as int32,
    via a sparse matmul of the explicit unary encodings (scipy, CPU, single
    threaded). Unary codes of two counts agree on exactly min(x, y) rungs.
    Row-blocked, so the (fully dense) sparse product stays small.
    """
    bb = a if b is None else b
    assert np.all(np.diff(a.rows) >= 0) and np.all(np.diff(bb.rows) >= 0)
    vocab = np.unique(np.concatenate([a.ids, bb.ids]))
    max_count = np.zeros(len(vocab), dtype=np.int64)
    for c in (a, bb):
        np.maximum.at(max_count, np.searchsorted(vocab, c.ids), c.counts)
    offset = np.cumsum(max_count) - max_count
    n_cols = int(max_count.sum())
    assert n_cols < 2**31
    ua = _unary_csr(a, vocab, offset, n_cols)
    ubt = (ua if b is None else _unary_csr(bb, vocab, offset, n_cols)).T.tocsr()
    out = np.empty((a.n, bb.n), dtype=np.int32)
    step = max(1, EXACT_BLOCK_ENTRIES // max(bb.n, 1))
    for i in range(0, a.n, step):
        out[i : i + step] = (ua[i : i + step] @ ubt).toarray()
    return out


def tanimoto_from_mins(mins: np.ndarray, mass_a: np.ndarray, mass_b: np.ndarray) -> np.ndarray:
    out = np.add.outer(mass_a.astype(np.float64), mass_b.astype(np.float64))
    out -= mins
    np.maximum(out, 1, out=out)
    return np.divide(mins, out, out=out)


def exact_tmm(a: COO, b: COO | None = None) -> np.ndarray:
    """Exact T_MM matrix (float64). Also the "exact" method in timings."""
    bb = a if b is None else b
    return tanimoto_from_mins(exact_mins(a, b), a.mass(), bb.mass())


def exact_cache_path(fp: str, kind: str, n: int):
    return cfg.CACHE_DIR / f"exact_{fp}_{kind}_n{n}.npz"


def save_exact(fp: str, kind: str, mins: np.ndarray, mass: np.ndarray) -> None:
    np.savez(exact_cache_path(fp, kind, len(mass)), mins=mins, mass=mass)


def load_exact(fp: str, kind: str, n: int = cfg.N_EVAL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(T, mins, mass) for the first n eval molecules, cached. T is float64."""
    path = exact_cache_path(fp, kind, n)
    if not path.exists():
        coo = load_zinc(fp)["eval"].as_kind(kind).head(n)
        save_exact(fp, kind, exact_mins(coo), coo.mass())
    z = np.load(path)
    mins, mass = z["mins"], z["mass"]
    return tanimoto_from_mins(mins, mass, mass), mins, mass


def concat(*coos: COO) -> COO:
    """Stack the molecules of several COOs (rows renumbered)."""
    offsets = np.cumsum([0] + [c.n for c in coos[:-1]])
    return COO(
        np.concatenate([c.rows + o for c, o in zip(coos, offsets)]),
        np.concatenate([c.ids for c in coos]),
        np.concatenate([c.counts for c in coos]),
        np.concatenate([c.comp for c in coos]),
        int(sum(c.n for c in coos)),
    )


def take(coo: COO, idx: np.ndarray) -> COO:
    """The molecules `idx` (in that order) as a new COO."""
    starts = np.searchsorted(coo.rows, np.arange(coo.n + 1))
    parts = [np.arange(starts[i], starts[i + 1]) for i in idx]
    sel = np.concatenate(parts)
    rows = np.repeat(np.arange(len(idx)), [len(p) for p in parts])
    return COO(rows, coo.ids[sel], coo.counts[sel], coo.comp[sel], len(idx))
