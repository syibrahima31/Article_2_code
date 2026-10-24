# Paper 2 — InceptionTime-EDL (IEEE CNRIA 2026, article 80)

- `camera_ready/CNRIA26_paper_80.pdf` : version officielle, certifiée IEEE PDF eXpress (27 sept. 2026).
- `camera_ready/sources/` : sources LaTeX **reconstruites le 24 oct. 2026** à partir de ce PDF, les originales ayant été perdues.
  Compiler : `cd camera_ready/sources && latexmk -pdf paper_80.tex`.
  Le PDF obtenu reproduit l'original page pour page et ligne pour ligne (même texte, mêmes coupures de ligne, mêmes 7 pages ; chaque mot à moins de 1 pt de sa position d'origine).
  Les figures viennent de `scripts/make_paper2_reviewer_figures.py --split patient` (cache `outputs/paper2_reviewer/`).
- `presentation/` : deck beamer (thème Oxford), reconstitué à partir de l'historique des sessions Claude (état du 15 oct.). Compiler avec `latexmk -lualatex cnria2026_edl.tex`. Script oral : `script_oral_CNRIA2026_paper80.pdf`.
