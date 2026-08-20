# Build the LaTeX report.  Usage: make | make clean | make pdflatex
.PHONY: all clean pdflatex watch

all:
	latexmk -xelatex -interaction=nonstopmode main.tex

pdflatex:
	@echo ">> Remember to set \\PDFLATEXtrue in main.tex before using this target."
	latexmk -pdf -interaction=nonstopmode main.tex

watch:
	latexmk -xelatex -pvc main.tex

clean:
	latexmk -C
	rm -f *.bbl *.bcf *.run.xml
