"""Molecule render for the unary/thermometer-encoding figure (S3.2, count
fingerprints): a molecule with a repeated radius-0 substructure (three
-CH2- groups), showing why counts need to be thermometer-encoded to unary
before their min-max Tanimoto becomes a dot product.

Reuses the render() helper from fig_toy_folding_example.py rather than
duplicating it.
"""

from __future__ import annotations

from fpx.config import FIGURES_DIR
from fig_toy_folding_example import render

MOLECULES = {
    "toy_mol3": "CCCCO",  # 1-butanol
}


def main() -> None:
    for name, smiles in MOLECULES.items():
        out = FIGURES_DIR / f"{name}.png"
        render(smiles, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
