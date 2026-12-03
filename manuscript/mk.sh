#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
J=Reliableformer_AIS_revised
pdflatex -interaction=nonstopmode -halt-on-error "$J" >/dev/null
bibtex "$J" >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "$J" >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "$J" >/dev/null
for doc in Reliableformer_SI Response_to_Reviewers; do
  pdflatex -interaction=nonstopmode -halt-on-error "$doc" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$doc" >/dev/null
done
echo "manuscript pages: $(pdfinfo "$J.pdf" | awk '/Pages/{print $2}')"
echo "bibliography items: $(grep -c '^\\bibitem' "$J.bbl")"
echo "supporting information pages: $(pdfinfo Reliableformer_SI.pdf | awk '/Pages/{print $2}')"
echo "response pages: $(pdfinfo Response_to_Reviewers.pdf | awk '/Pages/{print $2}')"
