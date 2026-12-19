# Paper: Experiments with Registers in Causal Video Diffusion Transformers

Final version, synced on 2026-12-18 from the collaboration working copy. The main text has five sections (introduction, related work, model and attention patterns, experiments, conclusion and future work), followed by the references and appendices A–F (model and training details, additional Q1 results, Q2 details, deviations, samples, AI statement). 11 pages in all.

- `main.tex`, `refs.bib`: the paper (ACM `sigconf`, `nonacm`). `main.pdf` is built from these files.
- Figures are read from `../results/figures/`. They are `paper_q1.pdf`, `q1_140k_curves.pdf`, `samples_140k_a.pdf`, `samples_140k_b.pdf` and `samples_70k_clip3.pdf`.
- Scripts to regenerate them, run from the repo root:
  - `python scripts/paper_numbers.py --out results/figures/paper_q1` recomputes every paired Q1 difference in Table 1 from the per-clip evaluation files and redraws Figure 2.
  - `python scripts/paper_samples.py` assembles the sample figures from the saved evaluation samples.
  - `python scripts/plot_runs.py` draws the training curves.
- Every other number is copied from the experiment READMEs under `results/`.

Build (the outdir keeps auxiliary files out of the repo):

    cd paper && latexmk -pdf -outdir=build main.tex && cp build/main.pdf main.pdf
