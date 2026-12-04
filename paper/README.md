# Paper: register attention in a small causal video DiT

Four-page main text (sections 1–6 and references), then appendices A–D.

- `main.tex`, `refs.bib`: the paper (ACM `sigconf`, `nonacm`, as in the course's earlier draft).
- Figures are read from `../results/figures/` (`paper_q1.pdf`, `q1_140k_curves.pdf`).
- `python scripts/paper_numbers.py --out results/figures/paper_q1` (from the repo root) recomputes every paired Q1 difference in Table 1 from the per-clip evaluation files and redraws Figure 2.
- Every other number is copied from the experiment READMEs under `results/`.

Build (the outdir keeps auxiliary files out of the repo):

    cd paper && latexmk -pdf -outdir=build main.tex && cp build/main.pdf main.pdf
