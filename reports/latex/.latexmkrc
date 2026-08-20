# latexmk configuration: XeLaTeX + biber (Vietnamese support)
$pdf_mode        = 5;      # 5 = xelatex
$xelatex         = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex_use      = 2;
$biber           = 'biber %O %S';
$clean_ext       = 'bbl bcf run.xml synctex.gz fdb_latexmk fls';
