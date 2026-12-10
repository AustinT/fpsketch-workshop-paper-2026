#!/usr/bin/env bash
# Compile the poster (61 cm x 85 cm portrait) with pdflatex -> fpsketch_poster.pdf
set -euo pipefail
cd "$(dirname "$0")"
command -v pdflatex >/dev/null 2>&1 || { echo "error: pdflatex not found on PATH." >&2; exit 1; }
# two passes: tikzposter/tikz need a second run for node/layout settling
pdflatex -interaction=nonstopmode -halt-on-error fpsketch_poster.tex
pdflatex -interaction=nonstopmode -halt-on-error fpsketch_poster.tex
echo "Built fpsketch_poster.pdf"
