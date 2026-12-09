"""Toy-example molecule renders for the section-2 folding/sort-and-slice figure.

Not a numerical experiment -- just renders the two illustrative molecules
(with explicit hydrogens) used in the hand-worked collision/drop example in
the paper text. The fingerprint bookkeeping (which fragment collides, which
gets dropped, resulting Tanimoto values) is worked out by hand in the paper
and is not recomputed here; this script only produces the two images.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

from fpx.config import FIGURES_DIR

MOLECULES = {
    "toy_mol1": "CCO",  # ethanol
    "toy_mol2": "C=CCCO",  # 3-buten-1-ol
}


def render(smiles: str, path) -> None:
    mol = Chem.MolFromSmiles(smiles)
    molH = Chem.AddHs(mol)
    AllChem.Compute2DCoords(molH)
    drawer = rdMolDraw2D.MolDraw2DCairo(500, 400)
    opts = drawer.drawOptions()
    opts.padding = 0.15
    drawer.DrawMolecule(molH)
    drawer.FinishDrawing()
    path.write_bytes(drawer.GetDrawingText())


def main() -> None:
    for name, smiles in MOLECULES.items():
        out = FIGURES_DIR / f"{name}.png"
        render(smiles, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
