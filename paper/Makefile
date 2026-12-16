LUALATEX ?= lualatex
LATEXMK  ?= latexmk
TEXFLAGS ?= -interaction=nonstopmode -halt-on-error

FIGURES := $(wildcard figures/fig*.pdf)

.PHONY: all ja en preprint clean distclean

all: ja en preprint

ja: manuscript_ja.pdf

en: M2026I.pdf

preprint: M2026I-preprint.pdf

manuscript_ja.pdf: manuscript_ja.tex $(FIGURES)
	$(LUALATEX) $(TEXFLAGS) manuscript_ja.tex
	$(LUALATEX) $(TEXFLAGS) manuscript_ja.tex

M2026I.pdf: M2026I.tex references.bib $(FIGURES)
	$(LATEXMK) -pdf $(TEXFLAGS) M2026I.tex

M2026I-preprint.pdf: M2026I-preprint.tex M2026I.tex references.bib $(FIGURES)
	$(LATEXMK) -pdf $(TEXFLAGS) M2026I-preprint.tex

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.fls *.fdb_latexmk *.synctex.gz *Notes.bib

distclean: clean
	rm -f manuscript_ja.pdf M2026I.pdf M2026I-preprint.pdf
