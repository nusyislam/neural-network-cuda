#!/usr/bin/env bash
# Build report/report.docx (default) and/or report/report.pdf from report/report.md with
# pandoc; the same approach as the decision-tree project's report/build_pdf.sh.
#   usage: report/build.sh [docx|pdf|all]
# Both outputs get the same preprocessing: the markdown title block is replaced by pandoc
# metadata, and the HTML source comments are stripped (they stay in report.md). The docx
# needs only pandoc; its table of contents is filled (with page numbers) by LibreOffice
# when available, which is also used to count the pages. The PDF needs tectonic or xelatex.
set -euo pipefail
cd "$(dirname "$0")"
WHAT=${1:-docx}
case "$WHAT" in pdf|docx|all) ;; *) echo "usage: $0 [docx|pdf|all]" >&2; exit 2 ;; esac

tmp=$(mktemp --suffix=.md)
trap 'rm -f "$tmp"' EXIT
# Drop the markdown title block (heading through the date line); the metadata supplies it.
awk 'NR==1 && /^# /{skip=1} skip && /^(January|February|March|April|May|June|July|August|September|October|November|December) [0-9]/ {skip=0; next} !skip' report.md \
  | sed 's|^Every table and numeric claim is followed by an HTML comment naming the file it comes from\.|Every table and numeric claim in `report/report.md` is followed by an HTML comment naming the file it comes from; the comments are omitted here.|' \
  > "$tmp"

COMMON=(
  -f markdown-implicit_figures+pipe_tables+tex_math_dollars+lists_without_preceding_blankline
  --lua-filter pdf/filter.lua --resource-path=.:..
  --toc --toc-depth=2
  -M title="ESE 327 Project 3: Feedforward Neural Network Classifier"
  -M author="Nusy Islam"
  -M subtitle="ESE 327, Prof. Alex Doboli — Stony Brook University"
  -M date="December 10, 2026"
)

build_pdf() {
  local engine=${PDF_ENGINE:-$(command -v tectonic || command -v xelatex || true)}
  [ -n "$engine" ] || { echo "need tectonic or xelatex for the PDF" >&2; exit 1; }
  pandoc "$tmp" "${COMMON[@]}" -H pdf/header.tex --pdf-engine="$engine" \
    -V documentclass=article -V fontsize=11pt -V geometry:margin=2.5cm -V papersize=letter \
    -V mainfont=texgyrepagella -V mainfontoptions="Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic" \
    -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.85" \
    -V colorlinks=true -V linkcolor=black -V urlcolor=blue -V toccolor=black \
    -o report.pdf
  echo "report/report.pdf: $(pdfinfo report.pdf 2>/dev/null | awk '/^Pages/{print $2}') pages"
}

build_docx() {
  local ref; ref=$(mktemp --suffix=.docx)
  python3 pdf/make_reference_docx.py "$ref"
  pandoc "$tmp" "${COMMON[@]}" --reference-doc="$ref" -o report.docx
  rm -f "$ref"
  if command -v soffice >/dev/null && /usr/bin/python3 -c 'import uno' 2>/dev/null; then
    /usr/bin/python3 pdf/docx_fill_toc.py report.docx
    # page count of the docx as LibreOffice lays it out (Word may differ slightly)
    local d; d=$(mktemp -d)
    soffice --headless --convert-to pdf --outdir "$d" report.docx >/dev/null 2>&1 || true
    if [ -f "$d/report.pdf" ] && command -v pdfinfo >/dev/null; then
      echo "report/report.docx: $(pdfinfo "$d/report.pdf" | awk '/^Pages/{print $2}') pages (LibreOffice layout)"
    fi
    rm -f "$d/report.pdf"; rmdir "$d"
  else
    echo "note: LibreOffice/python3-uno not found; the docx TOC fills in when Word updates fields" >&2
  fi
  echo "report/report.docx: $(stat -c %s report.docx) bytes"
}

case "$WHAT" in
  docx) build_docx ;;
  pdf)  build_pdf ;;
  all)  build_docx; build_pdf ;;
esac
