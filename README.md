# SkinVision assessment

SkinVision recommendation i.e. sv_recommendation catches about 97% of lesions that actually need a clinician, but roughly 44% of the people it escalates have a benign lesion. 
The goal could be to define a model that keeps that sensitivity while raising fewer false alarms.

Proposed model is trained on the seven-class diagnosis (`dx`). The user-facing "see clinician" decision is derived from the predicted probabilities: escalate when `P(akiec) + P(bcc) + P(mel)` is above a cutoff. The proposed system reads the photo and is described in [model_design.md](model_design.md). The dataset has no images, so the runnable model uses demographics only, as a lower bound.

## The approach, in three notebooks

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

- Training label: the seven-class `dx` column.
- `sv_recommendation` is not a feature or a label; it is the baseline from the sv app.
- A lesion is escalated by today's app if any of its observations is `high`. Unassessable cases are counted but not scored.
- Repeated image rows collapse to one. If their recommendations disagree, `high` wins.
- The model's cutoff is chosen on validation dataset to match the app's recommendation sensitivity. Test lesions are scored once.
- Clinic, app version, and plan are not features. Thus, they are left out.
