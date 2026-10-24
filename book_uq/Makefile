# Compilation du manuel (pdflatex + bibtex + glossaries + makeindex)
MAIN = main

.PHONY: all clean cleanall

all:
	pdflatex -interaction=nonstopmode $(MAIN)
	-bibtex $(MAIN)
	-makeglossaries $(MAIN)
	-makeindex $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN)
	pdflatex -interaction=nonstopmode $(MAIN)

clean:
	rm -f *.aux *.log *.toc *.lof *.lot *.out *.bbl *.blg \
	      *.glo *.gls *.glg *.acn *.acr *.alg *.ist *.idx *.ind *.ilg \
	      chapters/*.aux backmatter/*.aux frontmatter/*.aux

cleanall: clean
	rm -f $(MAIN).pdf
