# fpsketch workshop paper (2026)

[![arXiv](https://img.shields.io/badge/arXiv-2612.15163-b31b1b.svg)](https://arxiv.org/abs/2612.15163)

Source, code and raw results for the paper
**"fpsketch: GPU-friendly min-max Tanimoto similarity for count fingerprints"**
(Austin Tripp, ML4Molecules workshop, 2026).

The `fpsketch` package itself lives at <https://github.com/AustinT/fpsketch>
and is available on PyPI: `pip install fpsketch`.
The experiments here use the released version `fpsketch==0.1.0`.

## Layout

| | |
|---|---|
| `fpsketch_ml4mols.tex`, `sections/` | LaTeX source of the paper |
| `references.bib`, `neurips_2026.sty` | bibliography and style file |
| `build.sh` | compiles the paper with `pdflatex` + `bibtex` |
| `poster/` | workshop poster (A1 portrait). See [`poster/README.md`](poster/README.md) |
| `experiments/` | all experiment code, raw results (`results/`), figures and tables. See [`experiments/README.md`](experiments/README.md) |
| `experiments/data/` | input data (ZINC250k SMILES, TDC ADMET splits; see [Data](#data)) |

Every figure, table and number in §5 and Appendix D of the paper is generated
from the CSV files in `experiments/results/` by `experiments/make_figures.py`
and `experiments/make_numbers.py`. The paper reads numbers from
`experiments/tables/numbers.tex` (via `\res{key}`) and includes figures from
`experiments/figures/`.

## Reproducing the paper

Requirements: [uv](https://docs.astral.sh/uv/) for the Python environment, and
a LaTeX distribution with `pdflatex` and `bibtex` for the paper.

**1. Rebuild the PDF** from the committed figures and tables:

```bash
./build.sh                    # -> fpsketch_ml4mols.pdf
```

**2. Regenerate every figure, table and number** from the committed result CSVs
(no experiments are rerun):

```bash
cd experiments
uv sync                       # creates .venv from uv.lock
uv run python make_figures.py # -> figures/, tables/
uv run python make_numbers.py # -> tables/numbers.tex
cd .. && ./build.sh
```

Figures render their text with LaTeX whenever `latex` is on the `PATH`. This
needs the `cm-super` fonts, which full MacTeX/TeX Live include; on
Debian/Ubuntu, install `cm-super` and `dvipng`. Without LaTeX, matplotlib's own
text rendering is used and the figures will look slightly different.
`make_figures.py` reports a failing figure as `FAILED <name>` and carries on,
so check its output.

**3. Rerun every experiment** from scratch (about 6.5 hours on the M1 Pro below):

```bash
cd experiments
rm -rf results/main results/downstream   # see below
./run_all.sh                                                      # full protocol
SEEDS=2 DS_SEEDS=2 OFFSET_SEEDS=10 THEORY_SEEDS=20 ./run_all.sh   # quick check
```

`run_all.sh` is resumable: `run_main.py` and `run_downstream.py` skip every job
whose per-job CSV already exists in `results/main/` or `results/downstream/`.
These are committed, so without the `rm` those two steps would rerun nothing
and only re-collect the committed results. Every other step reruns and
overwrites the committed CSVs (`git diff` shows what changed).

All randomness is seeded, so accuracy results should match. Timings will not:
the paper's timings were measured on an Apple M1 Pro (16 GB, CPU + MPS; full
details in `experiments/tables/hardware.tex`). On machines without MPS,
similarity timings run on CPU only.

## Data

`experiments/data/` contains copies of public datasets, included so the
experiments run offline. Please cite the original sources if you use them:

- **ZINC250k** (`zinc250k.smiles.gz`): the 250k-molecule subset of ZINC
  released by Gómez-Bombarelli et al.,
  "Automatic Chemical Design Using a Data-Driven Continuous Representation of
  Molecules", *ACS Central Science* 4(2), 2018
  ([doi:10.1021/acscentsci.7b00572](https://doi.org/10.1021/acscentsci.7b00572)),
  drawn from the ZINC database (Irwin et al., "ZINC: a free tool to discover
  chemistry for biology", *J. Chem. Inf. Model.* 52(7), 2012,
  [doi:10.1021/ci3001277](https://doi.org/10.1021/ci3001277)).
- **TDC ADMET benchmark group** (`tdc_admet/`): train/validation and test
  splits from Therapeutics Data Commons (Huang et al., "Therapeutics Data
  Commons: Machine Learning Datasets and Tasks for Drug Discovery and
  Development", NeurIPS Datasets and Benchmarks, 2021; <https://tdcommons.ai>).
  Each task comes from its own original publication. See the TDC website for
  the per-dataset sources and licenses.

## Citation

If you use this work, please cite:

```bibtex
@misc{tripp2026fpsketch,
  title         = {fpsketch: {GPU}-friendly min-max {Tanimoto} similarity for count fingerprints},
  author        = {Tripp, Austin},
  year          = {2026},
  eprint        = {2612.15163},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.15163},
  note          = {ML4Molecules workshop}
}
```

## License

The code in this repository is released under the MIT license (see `LICENSE`).
The datasets in `experiments/data/` remain under the terms of their original
sources (see above).
