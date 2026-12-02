# Paper

`main.tex` is an IEEE conference paper (`IEEEtran`, conference option) with `refs.bib` and the figures in `figures/`. To compile on Overleaf, upload this folder as a project (keep `figures/` beside `main.tex`), set `main.tex` as the main file, and use pdfLaTeX with BibTeX (pdfLaTeX, BibTeX, pdfLaTeX twice); it needs only standard packages (`cite`, `graphicx`, `booktabs`, `multirow`, `array`, `xcolor`, `amsmath`, `hyperref`). It was compiled once with Tectonic (XeTeX engine) with no errors, no undefined references or citations and no overfull boxes: about 10 pages of text and figures plus about one page of references and acknowledgements (11 in all). Float placement may differ on Overleaf.
`main.pdf` is the compiled paper (2 Nov 2026, 11 pages). It was built with Tectonic (XeTeX) on a copy of `main.tex` that loads TeX Gyre Termes (a Times clone) through `fontspec`, since XeTeX has no Times otherwise; pdfLaTeX on Overleaf uses IEEEtran's own Times and needs no change. Rebuild it from Overleaf after any edit.

The authors are filled in and there is no acknowledgements section. The reproducibility statement promises a public repository on publication; add its link when it exists.

Figures: `fig_a_pi5.png` and `fig_d_int8.png` are copies of the study charts with three legend labels re-typeset to remove internal wording (the unedited charts are in `study/results/figures/`); `fig_a_m34_panel_a.png` is panel (a) of `fig_a_m34.png`; `fig_pipeline.png` is the method overview (`study/results/figures/story/s00_pipeline.png`); `fig_c_ratio.png` and `fig_b_nms.png` are unchanged. If the charts are regenerated, fix the legend labels in `study/scripts` instead and recopy.

References were each checked against a primary page on 2 Nov 2026 (arXiv abstract pages, Crossref DOI metadata, publisher or proceedings pages, the Ultralytics repository); Rey et al. 2025 and Habash et al. 2025 were added.
