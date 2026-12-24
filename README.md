# Password strength detection with machine learning

Can a model judge how strong a password is from its text alone? This project trains and compares seven classifiers on about 670,000 leaked passwords, using five strength levels.

The most useful result came before any modelling. **The labels in the popular Kaggle dataset are just password length**, so every model scores about 1.00 on them without learning anything about security. I relabelled the data with [zxcvbn](https://github.com/dropbox/zxcvbn), which estimates how many guesses an attacker needs. That turned it into a real problem, where the best model reaches a macro F1 of 0.665.

![Password length by class, before and after relabelling](results/figures/length_by_class.png)

## Results

Test set: 133,928 held-out passwords. The final settings were chosen on a separate validation set.

| Model | Accuracy | Macro F1 | Recall on `very_weak` |
|---|---:|---:|---:|
| **Random Forest** | **0.801** | **0.665** | 0.364 |
| XGBoost | 0.792 | 0.655 | 0.508 |
| Decision Tree | 0.752 | 0.609 | 0.519 |
| LinearSVC | 0.675 | 0.553 | 0.278 |
| Logistic Regression | 0.646 | 0.538 | 0.749 |
| Baseline: length rule | 0.618 | 0.466 | 0.583 |
| Baseline: majority class | 0.331 | 0.099 | 0.000 |

Macro F1 is the main metric because the classes are very uneven: `very_weak` is only 0.1% of the data.

![Confusion matrix of the Random Forest](results/figures/confusion_matrix_rf.png)

## What I learned

- **Check the labels first.** In the original dataset, `weak` is 1–7 characters, `medium` is 8–13 and `strong` is 14 or more. A two-line length rule gets a perfect score.
- **Tuning on a sample can mislead.** A random search on 200,000 rows picked an XGBoost model that underfits on the full training set (test F1 0.594, against 0.644 for the untuned one). Choosing on a full-size validation set raised it to 0.655.
- **Bigger is not better.** Cutting the Random Forest from 3.6 GB to 431 MB cost 0.004 F1 (0.669 to 0.665).

## How it works

1. **Relabel** each password with its zxcvbn score, from 0 (`very_weak`) to 4 (`very_strong`).
2. **Build 213 features**: 13 hand-made ones (length, character counts, Shannon entropy and others) and 200 character n-grams weighted with TF-IDF. TF-IDF is fitted on the training set only, to avoid leakage.
3. **Train** on 80% of the data, with class weights for the uneven classes.
4. **Tune** on a validation set taken from the training data.
5. **Analyse the errors** of the two best models.

## Limitations

- The models learn to imitate zxcvbn, so they cannot be more correct than it is. In a real product, use zxcvbn directly. The value here is in the analysis.
- Random Forest finds only 36% of the `very_weak` passwords. For a security tool, that is the class that matters most.
- The models see characters, not dictionaries. They often overrate passwords that look complex but follow a common pattern: `Summer2024!` is `medium` for zxcvbn, but XGBoost calls it `strong`.

## Run the demo

The demo shows the zxcvbn score next to each model's prediction. It runs locally, and passwords are not stored.

```bash
pip install -r requirements.txt
python web_app.py
```

Then open http://localhost:5000. Random Forest is missing from the demo by default because its file is too large for GitHub. To add it, run the notebooks.

## Reproduce the results

Download the dataset as described in [`data/README.md`](data/README.md). Then run the notebooks from the `notebooks/` folder in this order:

| Notebook | What it does |
|---|---|
| `1_eda` | Explores the data and shows the label problem |
| `1b_relabeling` | Creates the zxcvbn labels |
| `2_feature_engineering` | Builds the features |
| `3_models` | Trains the models (about 3 hours) |
| `3b_hyperparameter_analysis` | Validation and learning curves |
| `3_evaluation` | Compares the models |
| `4_error_analysis` | Looks at where the models fail |

`2_feature_engineering_original` and `scripts/train_original_3class.py` repeat the work on the original three labels, for comparison. Run the scripts from the repository root.

The notebooks are in Serbian. Notebook outputs that listed real passwords were removed.

## References

- Dataset: [Password Strength Classifier Dataset](https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset) (Kaggle)
- Mo, Kuang and Li, [Password Strength Detection via Machine Learning](https://arxiv.org/abs/2505.16439)
- [zxcvbn](https://github.com/dropbox/zxcvbn), the strength estimator by Dropbox

## Author

Natalija Gvozdenović
