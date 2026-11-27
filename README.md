# SkinVision assessment

Today's SkinVision advice catches about 97% of lesions that need a clinician, but roughly 44% of the people it escalates have a benign lesion. The goal here is a model that keeps that sensitivity and raises fewer false alarms.

The model is trained on the seven-class diagnosis (`dx`). The user-facing decision is derived from it: escalate when `P(akiec) + P(bcc) + P(mel)` is above a cutoff. The proposed system reads the photo and is described in [docs/model_design.md](docs/model_design.md). The bundle has no pixels, so the runnable model uses demographics only, as a lower bound.

The exercise is not a medical device.

## The story, in three notebooks

1. [notebooks/01_data.ipynb](notebooks/01_data.ipynb) — What are we working with? Cleaning, imbalance, why accuracy misleads, and today's app as the baseline.
2. [notebooks/02_split.ipynb](notebooks/02_split.ipynb) — How do we test fairly? A lesion-level split, stratified on diagnosis.
3. [notebooks/03_baseline.ipynb](notebooks/03_baseline.ipynb) — Can demographics alone beat the app? No, which is the case for the photo model.

## Run

```bash
uv sync --all-groups
uv run jupyter lab notebooks/
uv run skinvision-report   # notebook 3's comparison as one table
uv run pytest
```

## Code

```text
src/skinvision/config.py    class lists, the action set, split sizes
src/skinvision/data.py      load, clean, one row per lesion
src/skinvision/split.py     lesion-level train/val/test split, stratified on dx
src/skinvision/metrics.py   sensitivity, specificity, today's app, cutoff choice
src/skinvision/baseline.py  demographic model and the test comparison
src/skinvision/plots.py     chart helpers for the notebooks
```

## Decisions

- Training label: the seven-class `dx`. `sv_recommendation` is never a feature or a label; it is the baseline.
- A lesion is escalated by today's app if any of its photos is `high`. Unassessable cases are counted, not scored.
- Repeated image rows collapse to one. If their recommendations disagree, `high` wins, then `low`.
- The model's cutoff is chosen on validation to match the app's sensitivity. Test lesions are scored once.
- Clinic, app version, and plan are not features. They are slices for checking a model later.
