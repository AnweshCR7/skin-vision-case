# Models

Two models share one decision. Each estimates the chance a lesion needs a clinician, `P(akiec) + P(bcc) + P(mel)`. A cutoff turns that score into "see a clinician" or not. The cutoff is chosen on validation lesions so the sensitivity matches today's app, then applied once to the test lesions.

Only the first model is trained. The dataset has metadata and no photos.

## Demographic features model model

This is the model in `src/skinvision/baseline.py`. It uses age, sex, and body site, one row per lesion.

Missing age is filled with the median age from the training lesions, then scaled. Sex and body site are turned into yes/no columns. A missing sex or site becomes its own category, so a blank is not treated as a real value.

The classifier is multinomial logistic regression. It predicts the seven diagnoses: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`. Nevi are most of the rows, so each class is weighted to balance that. A mistake on a rare diagnosis then counts as much as a mistake on a nevus. Scikit-learn fits this by cross-entropy. There is no separate loss written in this repository.

The user does not see the top class. The decision score is the sum of the three diagnoses that should see a clinician. A lesion can be mostly a mole and still be escalated, when the melanoma probability is high enough to act. The top class is kept for the confusion matrix, so a missed melanoma can be told apart from a missed basal cell carcinoma.

`sv_recommendation` is not an input and not a training label. It is today's app, and the model is compared against it. Clinic, app version, and plan are not inputs either. They describe where the row came from. They are useful later as slices, for example holding out one clinic or one app version.

## Photo model

Not chosen yet. The photos are not in this bundle, and the architecture is still open.
