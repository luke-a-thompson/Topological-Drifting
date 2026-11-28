#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export TEXINPUTS="${PAPER_DIR}/local-tex:"
cd "${PAPER_DIR}"

pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex

rm -f -- main.aux main.bbl main.blg main.log main.out
