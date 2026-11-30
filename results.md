# Results

All four rows are the same test lesions. Each learned model picks its cutoff on validation lesions so the sensitivity matches the app there (97.4%), then that cutoff is applied once. Unassessable lesions are counted and left out of the rates.

The fine-tuned ResNet-18 started from ImageNet weights and was updated for 50 epochs on the 5,994 training photos, with class-weighted cross-entropy and Adam at a learning rate of 0.0001. Validation lesions were not used during that fit. Its row below uses `outputs/resnet18_finetuned.pt` as the feature extractor, then the same logistic regression and cutoff rule as the pretrained image model. The validation cutoff for that row is 0.000610.

| Approach | Sensitivity | Specificity | Accuracy | Escalation rate | Caught | Missed | False alarms | Unassessable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| App | 0.961 | 0.854 | 0.871 | 0.275 | 222 | 9 | 181 | 26 |
| Demographic model | 0.987 | 0.173 | 0.301 | 0.852 | 228 | 3 | 1023 | 26 |
| Pretrained image model | 0.952 | 0.413 | 0.498 | 0.644 | 220 | 11 | 726 | 26 |
| Fine-tuned image model | 0.935 | 0.657 | 0.701 | 0.436 | 216 | 15 | 424 | 26 |

On this test set the 50-epoch features raise fewer false alarms than the pretrained features (424 against 726) and fewer than age, sex, and site (1023). Sensitivity on the test lesions is 0.935, below the app's 0.961. The app still raises fewer false alarms (181).
