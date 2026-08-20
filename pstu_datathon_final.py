"""
PSTU Data-Thon 2026 Vol. 1
Clean portfolio reference script.

Core workflow:
- load train/test
- identify 350 feature columns and categorical features
- stratified 5-fold CatBoost OOF evaluation
- ROC-AUC / Average Precision / F1 evaluation
- final CatBoost fit
- top-K submission generation

The competition's final submission used the portfolio submission strategy
documented in README.md. Tune TOP_K_RATE only after local validation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from catboost import CatBoostClassifier

TRAIN_PATH = Path("train.csv")
TEST_PATH = Path("test.csv")
SUBMISSION_PATH = Path("submission_top5.50.csv")

RANDOM_STATE = 42
N_SPLITS = 5
TOP_K_RATE = 0.055

CATBOOST_PARAMS = dict(
    iterations=1000,
    depth=8,
    learning_rate=0.03,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=RANDOM_STATE,
    verbose=False,
    allow_writing_files=False,
)

# 1. Load data
train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

feature_cols = [c for c in test_data.columns if c.startswith("feat_")]
X = train_data[feature_cols].copy()
y = train_data["TARGET"].astype(int).copy()
X_test = test_data[feature_cols].copy()

# 2. Categorical features
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
categorical_indices = [X.columns.get_loc(c) for c in categorical_cols]

print("Train:", train_data.shape)
print("Test :", test_data.shape)
print("Features:", len(feature_cols))
print("Categorical features:", len(categorical_cols))
print("Positive rate:", y.mean())

# 3. Basic validation
assert feature_cols == [c for c in train_data.columns if c.startswith("feat_")]
assert train_data["TARGET"].isin([0, 1]).all()
assert test_data["id"].is_unique

# 4. Stratified OOF CatBoost
skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

oof_proba = np.zeros(len(X))
test_fold_proba = np.zeros(len(X_test))
fold_auc, fold_ap = [], []

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    model = CatBoostClassifier(
        **CATBOOST_PARAMS,
        cat_features=categorical_indices,
    )

    model.fit(
        X.iloc[tr_idx],
        y.iloc[tr_idx],
        eval_set=(X.iloc[va_idx], y.iloc[va_idx]),
        early_stopping_rounds=100,
    )

    va_proba = model.predict_proba(X.iloc[va_idx])[:, 1]
    te_proba = model.predict_proba(X_test)[:, 1]

    oof_proba[va_idx] = va_proba
    test_fold_proba += te_proba / N_SPLITS

    fold_auc.append(roc_auc_score(y.iloc[va_idx], va_proba))
    fold_ap.append(average_precision_score(y.iloc[va_idx], va_proba))

    print(
        f"Fold {fold}: ROC-AUC={fold_auc[-1]:.6f}, "
        f"AP={fold_ap[-1]:.6f}"
    )

print("\nOOF ROC-AUC:", roc_auc_score(y, oof_proba))
print("OOF Average Precision:", average_precision_score(y, oof_proba))

# 5. Local top-K F1 check
n_pos = max(1, int(round(len(oof_proba) * TOP_K_RATE)))
oof_pred = np.zeros(len(oof_proba), dtype=int)
oof_pred[np.argsort(oof_proba)[-n_pos:]] = 1

print("Top-K rate:", TOP_K_RATE)
print("OOF F1:", f1_score(y, oof_pred))

# 6. Final model on all training data
final_model = CatBoostClassifier(
    **CATBOOST_PARAMS,
    cat_features=categorical_indices,
)
final_model.fit(X, y)

# 7. Test prediction
test_proba = final_model.predict_proba(X_test)[:, 1]
n_test_pos = max(1, int(round(len(test_proba) * TOP_K_RATE)))

test_pred = np.zeros(len(test_proba), dtype=int)
test_pred[np.argsort(test_proba)[-n_test_pos:]] = 1

# 8. Submission
submission = pd.DataFrame({
    "id": test_data["id"],
    "TARGET": test_pred,
})

assert submission["id"].equals(test_data["id"])
assert submission["id"].is_unique
assert submission["TARGET"].isin([0, 1]).all()

submission.to_csv(SUBMISSION_PATH, index=False)

print("\nSaved:", SUBMISSION_PATH)
print(submission["TARGET"].value_counts())
