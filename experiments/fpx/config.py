"""Constants shared by every experiment. Change them here, not in scripts."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # experiments/
DATA_DIR = HERE / "data"
ZINC_PATH = DATA_DIR / "zinc250k.smiles.gz"
TDC_DIR = DATA_DIR / "tdc_admet"
CACHE_DIR = HERE / "cache"  # recomputable intermediates (gitignored)
RESULTS_DIR = HERE / "results"
LOGS_DIR = HERE / "logs"
FIGURES_DIR = HERE / "figures"
for _p in (CACHE_DIR, RESULTS_DIR, LOGS_DIR, FIGURES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---- data -------------------------------------------------------------------
SPLIT_SEED = 0
N_FIT = 5_000  # used only to fit Sort & Slice's vocabulary
N_EVAL = 5_000  # every accuracy / timing experiment (except the n-scaling plot)
N_EXTRA = 1_000  # held-out pool: retrieval queries
FINGERPRINTS = ("ecfp4", "giant")
KINDS = ("count", "binary")

# ---- methods ----------------------------------------------------------------
D_VALUES = (128, 256, 512, 1024, 2048, 4096, 8192)
K_MAX = max(D_VALUES)  # MinHash prefix trick: one signature at K_MAX per seed
DEFAULT_M = 4  # fpsketch's num_blocks default (library v0.1.0)
M_VALUES = (1, 2, 4, 8, 16)  # appendix "effect of m"
ICWS_TIMING_MAX_K = 2048  # ICWS encodes are timed (one per K) only up to here

# ---- protocol ---------------------------------------------------------------
N_SEEDS_ACCURACY = 10
N_SEEDS_DOWNSTREAM = 3
TIMING_SEED = 0  # the seed whose job also does all the timing
TIMING_REPEATS = 3  # timing = min over this many runs...
TIMING_SLOW_S = 3.0  # ...but a run slower than this is not repeated
# Peak bytes of any one blocked intermediate in the similarity kernels
# (e.g. a (b, n, K) comparison block). Fits a 16 GB MacBook comfortably.
BLOCK_BYTES = 256 * 2**20
