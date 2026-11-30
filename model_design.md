# Models

The models share one decision. Each estimates the chance a lesion needs a clinician, `P(akiec) + P(bcc) + P(mel)`. A cutoff turns that score into "see a clinician" or not. The cutoff is chosen on validation lesions so the sensitivity matches the app recommendations, then applied once to the test lesions.

The demographic model is the lower bound. The photo model has two versions. Both read the HAM10000 JPEGs. Training lesions fit what is allowed to learn. Validation lesions choose the cutoff. Test lesions are scored once.

## Demographic features model

This is the model in `src/skinvision/baseline.py`. It uses age, sex, and body site, one row per lesion.

Missing age is filled with the median age from the training lesions, then scaled. Sex and body site are turned into yes/no columns. A missing sex or site becomes its own category, so a blank is not treated as a real value.

The classifier is multinomial logistic regression. It predicts the seven diagnoses: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`. Nevi are most of the rows, so each class is weighted to balance that. A mistake on a rare diagnosis then counts as much as a mistake on a nevus. Scikit-learn fits this by cross-entropy. There is no separate loss written in this repository.

The user does not see the top class. The decision score is the sum of the three diagnoses that should see a clinician. A lesion can be mostly a mole and still be escalated, when the melanoma probability is high enough to act. The top class is kept for the confusion matrix, so a missed melanoma can be told apart from a missed basal cell carcinoma.

`sv_recommendation` is not an input and not a training label. It is today's app, and the model is compared against it. Clinic, app version, and plan are not inputs either. They describe where the row came from. They are useful later as slices, for example holding out one clinic or one app version.

## Photo model

Both versions use ResNet-18 and the same lesion split as `src/skinvision/split.py`. A lesion with several photos becomes one vector, the mean of its photo vectors. The decision score is again `P(akiec) + P(bcc) + P(mel)`.

The assessment table stores a numeric image id. The file on disk is `ISIC_<id>.jpg`, in `HAM10000_images_part_1` or `HAM10000_images_part_2`. The runnable code writes `outputs/assessment_with_image_path.csv` with that local path. Age, sex, and site are not inputs in either version.

### Pretrained weights

This is the model in `src/skinvision/image_baseline.py`. ResNet-18 keeps its ImageNet weights. Nothing in the network is updated. Each photo becomes a 512-d vector from the layer under the original classifier. Those vectors are cached in `outputs/resnet18_features.npz`.

The photos of a lesion are averaged. A standard scaler and a multinomial logistic regression are fit on the training lesions only. The regression predicts the seven diagnoses, with the same class weights as the demographic model. The cutoff is then chosen on validation and applied once to the test lesions.

Run it with `uv run python -m skinvision.image_baseline`.

### Fine-tuned weights

This is the model in `src/skinvision/finetune.py`. The same ResNet-18 starts from the ImageNet weights, and those weights are then updated on the training photos and the seven `dx` labels. The image transform is the same resize, center crop, and normalization the feature extractor uses. The loss is class-weighted cross-entropy, so a miss on a rare diagnosis counts as much as a miss on a nevus. Validation lesions are not used to stop training, because validation is reserved for the cutoff. The weights are written to `outputs/resnet18_finetuned.pt`.

After that fit, the backbone is frozen again. `image_baseline --checkpoint-path` embeds each photo with those weights, the photos of a lesion are averaged, and a new logistic regression is fit on the training lesions. The cutoff and the test score follow the same rule as the pretrained version. The four-way comparison is in [results.md](results.md).

```bash
uv run python -m skinvision.finetune
uv run python -m skinvision.image_baseline --checkpoint-path outputs/resnet18_finetuned.pt
```
