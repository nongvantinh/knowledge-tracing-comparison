# Build the defence slides.  Usage: make | make clean
#
# numbers.tex is generated, not written by hand: run
#     uv run python scripts/make_slide_numbers.py
# (or `uv run python scripts/make_report.py`, which calls it) after any change
# to experiments/results/.
.PHONY: all clean watch

all:
	latexmk -xelatex -interaction=nonstopmode slides.tex

watch:
	latexmk -xelatex -pvc slides.tex

clean:
	latexmk -C
