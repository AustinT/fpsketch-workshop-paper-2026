# Experiments

Code for §5 and Appendix D of the paper (`../fpsketch_ml4mols.tex`).

```bash
uv sync                      # Python env (fpsketch 0.1.0 from PyPI, torch, rdkit, ...)
rm -rf results/main results/downstream   # committed per-job results; else those jobs are skipped
./run_all.sh                 # everything, then all figures (resumable)
SEEDS=2 DS_SEEDS=2 OFFSET_SEEDS=10 THEORY_SEEDS=20 ./run_all.sh   # quick check
```

## Layout

| | |
|---|---|
| `fpx/` | shared code: every script imports it |
| `fpx/config.py` | all constants: n = 5000, d values, seeds, block sizes |
| `fpx/data.py` | ZINC split, fingerprints → COO arrays, cache, exact T |
| `fpx/methods.py` | every method: encoder (numpy/numba, CPU) + similarity (torch, CPU/MPS) |
| `fpx/metrics.py` | per-seed accuracy metrics |
| `fpx/timing.py` | timing protocol, hardware info |
| `fpx/plotting.py` | figure style, one colour/marker per method |
| `run_main.py` | accuracy + timing of every method (§5.1, §5.2, D.3, D.4 a/b/d, D.5 a, D.6, D.9) |
| `run_scaling.py` | time vs n (D.4 c) |
| `run_dataset.py` | dataset and fingerprint statistics (D.2) |
| `run_offset.py` | what causes the per-seed offset (D.5 c) |
| `run_theory.py` | comparison with Appendix B (D.7) |
| `run_downstream.py` | GP / SVM / random forest on TDC ADMET (D.8) |
| `run_retrieval.py` | similarity search (D.8) |
| `run_sb_example.py` | Swamidass–Baldi is not PSD: explicit examples (D.9) |
| `make_figures.py` | every figure (`figures/`) and table (`tables/`), from `results/*.csv` only |
| `fig_toy_folding_example.py` | molecule drawings `figures/toy_mol1.png`, `toy_mol2.png` for the worked folding example (not run by `run_all.sh`) |
| `fig_unary_encoding_example.py` | molecule drawing `figures/toy_mol3.png` for the worked unary-encoding example (not run by `run_all.sh`) |
| `tests/` | encoder checks (`uv run python -m tests.test_minhash`) |
| `cache/` | fingerprints and exact similarity matrices (gitignored, recomputable) |

## Protocol (summary)

* **Data.** 5000 random ZINC250k molecules (`eval`), plus 5000 disjoint ones
  used only to fit Sort & Slice (`fit`), plus 1000 held out for retrieval
  queries (`extra`). Fingerprints: ECFP4 and "giant" (ECFP12, FCFP12, atom
  pair, topological torsion, RDKit path with maxPath=7), counts and binary.
* **One code path.** Every method starts from the same COO arrays. RDKit
  fingerprinting is shared and excluded from method timings. fpsketch is the
  PyPI package (`fpsketch.encode_coo`); baselines are our fast
  re-implementations, with all randomness hashed (`fpx/hashing.py`).
* **Seeds.** Every metric is computed per seed and written to CSV; figures
  show the mean over seeds and the min–max range. Errors are never pooled
  across seeds.
* **Timing is part of the main run.** The seed-0 job of each
  (fingerprint, kind) also times every encode and similarity step (min of 3
  runs, 1 run if slower than 3 s) on CPU and MPS. `run_main.py all` runs these
  jobs first, one at a time, then the other seeds in parallel (1 thread each).
* **MinHash prefix trick.** K columns are independent and their subkeys are
  prefix-consistent, so the K-column signature is the first K columns of the
  K_MAX one. Non-timing seeds encode K_MAX once. Timing seeds encode each K
  separately (ICWS only up to K = 2048, plus K_MAX).
* **Similarity kernels** never form an (n, n, d) tensor; blocks are at most
  256 MB. MinHash signatures are compared with a row-blocked equality check.
* **MinHash is 32-bit and compiled.** Its cost is K hashes per unary rung
  (fpsketch: m), so the hash loop dominates. It is a fused numba loop with the
  32-bit `lowbias32` finalizer, which vectorizes (about 22x faster than numpy
  with 64-bit splitmix, single-threaded; accuracy unchanged within seed noise:
  accidental 32-bit collisions are ~1e-7 per pair). All encoders, including
  this one, are timed single-threaded; fpsketch's encoder is the pure-numpy
  PyPI package. Folded T_MM is timed with both an elementwise-min and a
  thermometer-matmul kernel, and the faster one is reported.

## Outputs

`results/main.csv` has one row per (fp, kind, method, d, seed), with
`encode_s`, `sim_s_cpu`, `sim_s_mps` (timing seed only) and the metrics in
`fpx/metrics.py`. Per-job CSVs and hardware/software info are in
`results/main/`; run logs go to `logs/` (not committed).

`results/theory_pairs.csv.gz` (per-pair theory comparison, D.7) is gzipped to
keep it small; pandas reads it directly.
