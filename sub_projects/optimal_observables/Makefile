# Build the LaTeX documents in sub_projects/optimal_observables/.
#   make                build both the reply and the manuscript
#   make reply_scipost  build reports/reply_scipost_2606.26248.pdf
#   make manuscript     build arxiv_submission/main_arxiv.pdf
#   make clean          remove the built PDFs and LaTeX by-products

LATEX  := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX := bibtex

REPLY_DIR  := reports
REPLY_BASE := reply_scipost_2606.26248
REPLY_PDF  := $(REPLY_DIR)/$(REPLY_BASE).pdf

MANUSCRIPT_DIR  := arxiv_submission
MANUSCRIPT_BASE := main_arxiv
MANUSCRIPT_PDF  := $(MANUSCRIPT_DIR)/$(MANUSCRIPT_BASE).pdf
MANUSCRIPT_FIGS := $(filter-out $(MANUSCRIPT_PDF),$(wildcard $(MANUSCRIPT_DIR)/*.pdf))

AUX_EXTS := aux log out toc bbl blg brf fls fdb_latexmk synctex.gz

.PHONY: all reply_scipost manuscript clean

all: reply_scipost manuscript

reply_scipost: $(REPLY_PDF)

manuscript: $(MANUSCRIPT_PDF)

$(REPLY_PDF): $(REPLY_DIR)/$(REPLY_BASE).tex
	cd $(REPLY_DIR) && $(LATEX) $(REPLY_BASE).tex && $(LATEX) $(REPLY_BASE).tex

$(MANUSCRIPT_PDF): $(MANUSCRIPT_DIR)/$(MANUSCRIPT_BASE).tex $(MANUSCRIPT_DIR)/biblio.bib $(MANUSCRIPT_FIGS)
	cd $(MANUSCRIPT_DIR) && $(LATEX) $(MANUSCRIPT_BASE).tex && $(BIBTEX) $(MANUSCRIPT_BASE) && $(LATEX) $(MANUSCRIPT_BASE).tex && $(LATEX) $(MANUSCRIPT_BASE).tex

# *Notes.bib are control files that revtex writes on every run.
clean:
	rm -f $(REPLY_PDF) $(MANUSCRIPT_PDF) \
	      $(foreach ext,$(AUX_EXTS),$(REPLY_DIR)/$(REPLY_BASE).$(ext) $(MANUSCRIPT_DIR)/$(MANUSCRIPT_BASE).$(ext)) \
	      $(REPLY_DIR)/*Notes.bib $(MANUSCRIPT_DIR)/*Notes.bib
