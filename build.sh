#!/usr/bin/env bash
# Compile the workshop paper with pdflatex.
set -euo pipefail

cd "$(dirname "$0")"

MAIN="fpsketch_ml4mols"

if ! command -v pdflatex >/dev/null 2>&1; then
  echo "error: pdflatex not found on PATH. Install a LaTeX distribution (e.g. MacTeX) first." >&2
  exit 1
fi

if ! command -v bibtex >/dev/null 2>&1; then
  echo "error: bibtex not found on PATH. Install a LaTeX distribution (e.g. MacTeX) first." >&2
  exit 1
fi

# pdflatex, then bibtex (needs the .aux from the first pass), then pdflatex
# three more times to resolve citations, references, and section numbers
# (two more isn't always enough to settle cross-references).
pdflatex -interaction=nonstopmode -halt-on-error "${MAIN}.tex"
bibtex "${MAIN}"
for i in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error "${MAIN}.tex"
done

echo "Built ${MAIN}.pdf"
