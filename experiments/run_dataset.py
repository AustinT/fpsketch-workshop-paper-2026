"""Appendix D.2: the dataset and fingerprints.

Writes
  results/dataset_mols.csv     molecular weight and heavy atoms, eval vs fit set
  results/dataset_per_mol.csv  nnz and total count per molecule, per fingerprint
                               and per component of the giant fingerprint
  results/dataset_summary.csv  median nnz / total count, max count, unique
                               substructures over the eval set
  results/dataset_radius.csv   Morgan radius 1..8: substructures per molecule
                               and unique substructures (justifies radius 6)
  figures/dataset_examples.png the first 8 eval molecules
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpx import config as cfg
from fpx import data

RADII = range(1, 9)


def main() -> None:
    from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator

    split = data.zinc_split()
    mols = {name: data.parse(split[name]) for name in ("fit", "eval")}
    pd.DataFrame(
        [
            {"set": name, "mol_wt": Descriptors.MolWt(m), "heavy_atoms": m.GetNumHeavyAtoms()}
            for name, ms in mols.items()
            for m in ms
        ]
    ).to_csv(cfg.RESULTS_DIR / "dataset_mols.csv", index=False)

    per_mol, summary = [], []
    for fp in cfg.FINGERPRINTS:
        coo = data.load_zinc(fp)["eval"]
        names = data.component_names(fp)
        parts = [("all", coo)] if len(names) == 1 else [("all", coo)] + [
            (name, _component(coo, c)) for c, name in enumerate(names)
        ]
        for comp, sub in parts:
            label = names[0] if (len(names) == 1) else comp
            nnz, mass = sub.nnz(), sub.mass()
            per_mol.append(pd.DataFrame({"fp": fp, "component": label, "nnz": nnz, "mass": mass}))
            summary.append(
                {
                    "fp": fp,
                    "component": label,
                    "median_nnz": float(np.median(nnz)),
                    "median_mass": float(np.median(mass)),
                    "mean_mass": float(mass.mean()),
                    "max_count": int(sub.counts.max()),
                    "unique_substructures": len(np.unique(sub.ids)),
                }
            )
    pd.concat(per_mol).to_csv(cfg.RESULTS_DIR / "dataset_per_mol.csv", index=False)
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(cfg.RESULTS_DIR / "dataset_summary.csv", index=False)
    print(summary_df.to_string(index=False))

    radius = []
    for r in RADII:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=r)
        fps = [gen.GetSparseCountFingerprint(m).GetNonzeroElements() for m in mols["eval"]]
        radius.append(
            {
                "radius": r,
                "median_nnz": float(np.median([len(f) for f in fps])),
                "unique_substructures": len(set().union(*fps)),
            }
        )
    radius_df = pd.DataFrame(radius)
    radius_df.to_csv(cfg.RESULTS_DIR / "dataset_radius.csv", index=False)
    print(radius_df.to_string(index=False))

    img = Draw.MolsToGridImage(mols["eval"][:8], molsPerRow=4, subImgSize=(300, 220))
    img.save(cfg.FIGURES_DIR / "dataset_examples.png")


def _component(coo: data.COO, c: int) -> data.COO:
    keep = coo.comp == c
    return data.COO(coo.rows[keep], coo.ids[keep], coo.counts[keep], coo.comp[keep], coo.n)


if __name__ == "__main__":
    main()
