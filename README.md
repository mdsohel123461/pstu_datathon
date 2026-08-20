# PSTU Data-Thon 2026 Vol. 1 — Binary Classification

A machine-learning solution for the **PSTU Data-Thon 2026 Vol. 1** Kaggle competition.

## Project Summary

This project tackles a highly imbalanced binary classification problem with:

- **76,020 training rows**
- **60,654 test rows**
- **350 feature columns**
- **1 target column:** `TARGET`
- **6 categorical features**
- No missing values in the feature matrix
- Training positive class: **3,008 / 76,020 ≈ 3.96%**

The final competition submission used the file:

`submission_top5.50.csv`

Final Kaggle score reported for that submission:

**0.171863117870**

> Note: the final Kaggle score is the competition result for the submitted file. It is not the same thing as the local cross-validation F1 score.

## Dataset Structure

### Train

```text
Shape: (76020, 351)
Features: feat_1 ... feat_350
Target: TARGET
```

### Test

```text
Shape: (60654, 351)
Features: feat_1 ... feat_350
Identifier: id
```

The notebook verifies that train and test contain the same 350 feature columns, while `TARGET` exists only in train and `id` exists only in test.

## Data Quality Checks

The preprocessing/diagnostic stage checked:

- Train/test feature consistency
- Data types
- Missing values
- Constant features
- Target distribution
- Test ID uniqueness

The feature matrix contained **0 missing values** in both train and test.

The training target was strongly imbalanced:

```text
TARGET = 0    73,012
TARGET = 1     3,008
```

This imbalance makes **F1 score, Average Precision (AP), and ranking quality** more informative than accuracy alone.

## Modeling Approach

Several tree-based approaches were investigated during experimentation:

1. LightGBM
2. CatBoost
3. XGBoost
4. CatBoost/XGBoost blending
5. Rank-based prediction
6. Quantile/calibration experiments
7. Pseudo-labeling experiments
8. Shift-aware diagnostics
9. 5-fold and 10-fold CatBoost ensembles

### Why CatBoost?

CatBoost was particularly suitable because the dataset contained categorical features alongside numerical features. The final notebook's main CatBoost pipeline used the original feature matrix directly and passed the categorical columns to CatBoost.

The strongest clean CatBoost 5-fold experiment reported:

- OOF ROC-AUC: **0.89694**
- OOF Average Precision: **0.36637**
- Top-5.75% local F1: **0.40141**

The five validation folds also produced stable ROC-AUC values, with a mean around **0.897** and standard deviation around **0.0059**.

## Cross-Validation

A stratified 5-fold strategy was used so that the rare positive class remained represented in every fold.

Typical fold sizes:

```text
Training fold:   60,816
Validation fold: 15,204
```

The positive-class ratio remained close to 3.96% in both training and validation folds.

## Threshold / Top-K Strategy

Because the competition problem is highly imbalanced, predicting class `1` for every row above the default 0.5 probability threshold is not necessarily optimal for F1.

Experiments therefore evaluated:

- Probability thresholds
- Top-K positive selection
- Rank-based selection
- Candidate positive rates around the high-performing local region

The final notebook explored submission rates around approximately **4%–6%**, including 5.50% and 5.75% candidates.

For the final competition submission, the selected file was:

```text
submission_top5.50.csv
```

## Train/Test Shift Investigation

A train-vs-test domain classifier was also tested.

The domain-classification AUC was approximately:

```text
0.63
```

This indicates a measurable but not extreme distribution difference between train and test.

Several potentially shifted features were investigated, including:

```text
feat_182
feat_175
feat_116
feat_97
feat_44
feat_306
feat_250
feat_72
feat_334
feat_190
```

These features were **not blindly removed**. Their distributions and relationships with the target were examined before deciding how to use them.

## Model Experiments

The project followed an iterative experimentation process:

### Baseline LightGBM

LightGBM was initially used as a fast tree-based baseline.

### CatBoost

CatBoost produced a stronger local result and became the primary model family.

### XGBoost

XGBoost was tested as a complementary model.

### Blending

CatBoost and XGBoost probability/rank blending was tested. Some local validation experiments improved F1 slightly, but the final notebook's later OOF experiments showed that CatBoost alone remained extremely competitive.

### Focal Loss

A CatBoost focal-loss experiment was tested for class imbalance, but it did not outperform the clean baseline on the key OOF metrics.

### Pseudo-Labeling

High-confidence test predictions were used to experiment with pseudo-labeling. The local improvement was small, so it was treated as an experiment rather than definitive evidence of better generalization.

### Calibration / Shift Correction

Isotonic calibration and mild domain-shift correction were also tested. These produced only small local changes, so they were not treated as guaranteed improvements.

## Final Submission

**Submission file:**

```text
submission_top5.50.csv
```

**Reported Kaggle score:**

```text
0.171863117870
```

The submission format is:

```text
id,TARGET
3496,0
17271,0
44259,0
...
```

The submission was checked to ensure:

- 60,654 rows
- Columns exactly `id` and `TARGET`
- Unique test IDs
- Submission IDs exactly match the test IDs
- Binary integer target predictions

## Important Lesson

One of the most important lessons from this project was the difference between **local validation performance and leaderboard performance**.

The project achieved local F1 values around **0.40** in several validation experiments, while the final Kaggle score was substantially lower.

This highlights the importance of:

- Robust cross-validation
- Avoiding over-optimization of a single validation split
- Monitoring train/test distribution shift
- Testing submission-rate assumptions
- Treating leaderboard performance as the final external evaluation
- Keeping experiments reproducible and separated from the final submission

## Repository Structure

A clean GitHub repository can use:

```text
pstu-datathon-2026/
│
├── README.md
├── LINKEDIN_POST.md
├── notebooks/
│   └── pstu_datathon_final.ipynb
│
├── data/
│   └── README.md
│
├── submissions/
│   └── submission_top5.50.csv
│
└── .gitignore
```

Do **not** commit the original competition dataset if the competition rules prohibit redistribution.

## Reproducibility

Recommended environment:

```text
Python 3.12
pandas
numpy
scikit-learn
catboost
xgboost
lightgbm
scipy
matplotlib
seaborn
```

The notebook used a Jupyter/Python 3.12 environment.

## Project Outcome

This project demonstrates a complete applied machine-learning workflow:

**data inspection → preprocessing → class-imbalance analysis → baseline modeling → CatBoost/XGBoost experiments → cross-validation → threshold/top-K optimization → distribution-shift analysis → submission validation → Kaggle evaluation.**

The main technical takeaway is that **strong local validation does not automatically guarantee strong leaderboard performance**, especially when the hidden test distribution or competition evaluation differs from the assumptions made during model selection.
