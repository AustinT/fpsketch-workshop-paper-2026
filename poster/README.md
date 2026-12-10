# Poster (ML4Molecules workshop)

A1 (59.4 cm x 84.1 cm) portrait, which fits the 61 x 85 cm workshop board with a small margin. Written with `tikzposter`.

```bash
./build.sh        # -> fpsketch_poster.pdf
```

| | |
|---|---|
| `fpsketch_poster.tex` | the poster |
| `usage_snippet.py` | the code listing shown on the poster (kept in a file because verbatim text cannot sit inside a tikzposter block) |

Needs `pdflatex` and these packages (all in TeX Live; on Debian/Ubuntu install
`texlive-latex-extra texlive-fonts-extra texlive-pictures`): `tikzposter`, `tcolorbox`,
`qrcode`, `fontawesome5`, `sourcesanspro`, `sourcecodepro`, `mathastext`.

Figures are re-used from `../experiments/figures/` and every number is read
from `../experiments/tables/numbers.tex` via `\res{key}`, as in the paper, so
the poster stays in sync with the committed results.

`tikzposter` has no custom-page-size option, so the preamble sets the page with
`\geometry` and recomputes tikzposter's layout widths; keep that block if you
change the class options. The PDF is git-ignored like the paper's.

Design: the hero banner and annotated figures are plain
TikZ/tcolorbox in `fpsketch_poster.tex`. The annotation callouts on the two figure
cards use coordinates relative to the figure (`x={(img.south east)}`), so if you
regenerate the figures with a different layout, re-check where they point.
