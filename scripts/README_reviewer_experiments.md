# Reviewer complementary experiments (CARI 2026 camera-ready, paper 1)

`scripts/reviewer_experiments.py` produces the three artifacts requested by the
reviewers, reusing the exact loss/training code of `src/training/experiments.py`
so the numbers stay consistent with the main paper.

All outputs are written to `outputs/mitdb_article/reviewer/`.

## What each command answers

| Command | Reviewer point | Output |
|---|---|---|
| `loss-trace` | R1 — "analysis of loss magnitudes and their evolution during training"; which term dominates | `loss_components.csv`, `loss_components.png` |
| `ablation` | R1 — "ablation study isolating the contribution of each component" (now multi-seed) | `ablation_multiseed.csv` (console: mean±std F1-macro & OOD-AUROC) |
| `balanced` | R1 — is the minority-class drop driven by data scarcity or by the model? | `balanced_per_class_f1.csv` (console: per-class F1) |

## Run locally (venv already set up)

```bash
source .venv/bin/activate

# 1) loss-magnitude trace (single hybrid run)
python -m scripts.reviewer_experiments loss-trace \
    --config configs/mitdb_article.yaml --device cpu

# 2) multi-seed component ablation
python -m scripts.reviewer_experiments ablation \
    --config configs/mitdb_article.yaml --device cpu --seeds 42 43 44 45 46

# 3) class-balanced hybrid
python -m scripts.reviewer_experiments balanced \
    --config configs/mitdb_article.yaml --device cpu
```

## Run on Google Colab (GPU) — recommended

Upload the repository (or `git clone` it), then in a Colab cell:

```python
!pip -q install torch numpy pandas scikit-learn pyyaml matplotlib
%cd /content/ThesisCode      # adjust to your path

# 1) loss trace (fast; ~a few minutes on GPU)
!python -m scripts.reviewer_experiments loss-trace \
    --config configs/mitdb_article.yaml --device cuda

# 2) multi-seed ablation (longest; 3 variants x 5 seeds)
!python -m scripts.reviewer_experiments ablation \
    --config configs/mitdb_article.yaml --device cuda --seeds 42 43 44 45 46

# 3) balanced setting
!python -m scripts.reviewer_experiments balanced \
    --config configs/mitdb_article.yaml --device cuda
```

The data (`data/mitdb/`) must be present in the working directory.

Use `--epochs N` on any command to shorten a run for a quick check.

## Putting results back into the paper

- **loss-trace figure**: copy
  `outputs/mitdb_article/reviewer/loss_components.png` into
  `papers/02_cari2026_hybrid/camera_ready/figures/`, then uncomment the marked
  `\begin{figure}` block near "Which term can dominate?" in `main.tex`.
- **ablation**: replace the seed-42 numbers of the "Ablation of Main
  Components" table with the multi-seed mean±std from `ablation_multiseed.csv`
  (and update the caption to say `n=5`).
- **balanced**: report the per-class F1 in the "Scarcity or modeling?"
  paragraph (e.g. whether class S recovers under balanced sampling).

> Note: `loss-trace` and `balanced` use a lightweight training loop (no early
> stopping / fine-tuning) for diagnostic speed; `ablation` uses the full
> `run_experiment` pipeline, identical to the main results.
