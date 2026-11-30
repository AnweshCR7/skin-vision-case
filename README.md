# SkinVision assessment

SkinVision recommendation i.e. sv_recommendation catches about 97% of lesions that actually need a clinician, but roughly 44% of the people it escalates have a benign lesion. 
The goal could be to define a model that keeps that sensitivity while raising fewer false alarms.

Proposed model is trained on the seven-class diagnosis (`dx`). The user-facing "see clinician" decision is derived from the predicted probabilities: escalate when `P(akiec) + P(bcc) + P(mel)` is above a cutoff. The proposed system reads the photo and is described in [model_design.md](model_design.md). The demographic model is the lower bound. The first photo model keeps a pretrained ResNet-18 frozen and fits a logistic regression on its features.

## The approach, in three notebooks

1. [notebooks/01_data.ipynb](notebooks/01_data.ipynb) — What are we working with? Cleaning, imbalance, why accuracy misleads, and today's app as the baseline.
2. [notebooks/02_split.ipynb](notebooks/02_split.ipynb) — How do we test fairly? A lesion-level split, stratified on diagnosis.
3. [notebooks/03_baseline.ipynb](notebooks/03_baseline.ipynb) — Can demographics alone beat the app? No, which is the case for the photo model.

## Run

```bash
uv sync --all-groups

# Notebooks: data, the lesion split, then the demographic comparison.
uv run jupyter lab notebooks/

# App against the demographic baseline, scored on the test lesions.
uv run python -m skinvision.main

# Pretrained ResNet-18 image baseline.
# Reads ~/Downloads/HAM10000_images_part_1 and HAM10000_images_part_2.
# Writes outputs/assessment_with_image_path.csv and reuses outputs/resnet18_features.npz.
uv run python -m skinvision.image_baseline

# Same image baseline, ignoring the feature cache.
uv run python -m skinvision.image_baseline --reextract

# Fine-tune ResNet-18 on the training photos. Writes outputs/resnet18_finetuned.pt.
# Loss and training accuracy go to outputs/tensorboard.
uv run python -m skinvision.finetune

# Watch that run. Leave this open while finetune is training.
uv run tensorboard --logdir outputs/tensorboard

# Image baseline using those fine-tuned weights instead of ImageNet.
uv run python -m skinvision.image_baseline --checkpoint-path outputs/resnet18_finetuned.pt

uv run pytest
```

The test comparison of the app, the demographic model, and both image models is in [results.md](results.md).

## Code

```text
src/skinvision/config.py         class lists, the action set, split sizes
src/skinvision/data.py           load, clean, one row per lesion
src/skinvision/split.py          lesion-level train/val/test split, stratified on dx
src/skinvision/metrics.py        sensitivity, specificity, today's app, cutoff choice
src/skinvision/baseline.py       demographic model and the test comparison
src/skinvision/image_baseline.py frozen ResNet-18 features and the image baseline
src/skinvision/finetune.py       fine-tune ResNet-18 on the training photos
src/skinvision/plots.py          chart helpers for the notebooks
```

## Decisions

- Training label: the seven-class `dx` column.
- `sv_recommendation` is not a feature or a label; it is the baseline from the sv app.
- A lesion is escalated by today's app if any of its observations is `high`. Unassessable cases are counted but not scored.
- Repeated image rows collapse to one. If their recommendations disagree, `high` wins.
- The model's cutoff is chosen on validation dataset to match the app's recommendation sensitivity. Test lesions are scored once.
- Clinic, app version, and plan are not features. Thus, they are left out.
