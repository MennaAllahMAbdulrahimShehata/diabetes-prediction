"""Compare several models, keep the best one, and report honest test metrics.

Run from the project root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import FEATURES, TARGET, clean, load_raw

SEED = 42
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def candidates() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=SEED),
        "SVM": SVC(class_weight="balanced", random_state=SEED),
    }


def pipeline(model):
    # Imputation and scaling live inside the pipeline so they are fitted on
    # training folds only (no information leaks from the validation data).
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def split():
    df = clean(load_raw())
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2,
                            stratify=df[TARGET], random_state=SEED)


def scores_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def train() -> tuple:
    X_train, X_test, y_train, y_test = split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_auc = {
        name: float(cross_val_score(pipeline(m), X_train, y_train, cv=cv, scoring="roc_auc").mean())
        for name, m in candidates().items()
    }
    best = max(cv_auc, key=cv_auc.get)  # chosen on training data only

    model = pipeline(candidates()[best]).fit(X_train, y_train)
    pred = model.predict(X_test)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    report = {
        "best_model": best,
        "cv_roc_auc": cv_auc,
        "test": {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, scores_of(model, X_test)),
        },
        "baseline_accuracy": accuracy_score(y_test, dummy.predict(X_test)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    return model, report


def main() -> None:
    model, report = train()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
