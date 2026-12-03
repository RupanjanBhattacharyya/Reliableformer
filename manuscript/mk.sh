J=Reliableformer_AIS_revised
pdflatex -interaction=nonstopmode $J >/dev/null 2>&1; bibtex $J >/dev/null 2>&1; pdflatex -interaction=nonstopmode $J >/dev/null 2>&1; pdflatex -interaction=nonstopmode $J >/dev/null 2>&1
grep -a -E "^! |Output written|Warning: (Reference|Citation)|Overfull \\\\hbox \([0-9]{2,}" $J.log | sort | uniq -c | head -30
echo "pages: $(pdfinfo $J.pdf | awk '/Pages/{print $2}') | bib items: $(grep -c bibitem $J.bbl)"
