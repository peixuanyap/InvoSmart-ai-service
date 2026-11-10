"""
Train the LHDN classification-code model.

    python -m train.seed_data                       # (re)generate synthetic rows
    python -m train.train_classifier                # train + group-aware CV report

Inputs
  train/data/classification_train.csv   synthetic (description, code, group)
  train/data/real_lines.csv             OPTIONAL — lines you typed from real receipts
                                        and user corrections exported from the DB.
                                        Same columns; rows are weighted 3x.

Model
  TF-IDF word uni/bi-grams + char_wb 2-5 grams  ->  LogisticRegression.
  Logistic regression (not a calibrated SVM) because it gives properly
  normalised probabilities natively, which the "Others" gate in classify.py
  relies on, and because with ~35 classes and a few thousand short strings
  it trains in seconds and is easy to explain to a panel.

Evaluation
  Group-aware stratified K-fold so augmented variants of one phrase never
  straddle train/test.  Report MACRO F1 (accuracy is dominated by 022).
  We also report the two numbers that matter for the product:
    * "special vs others" — did we correctly decide it is NOT 022?
    * top-3 accuracy — is the right code among the suggestions shown?
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.lexicon import SCENARIO_CODES, normalise  # noqa: E402


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=8.0, class_weight="balanced", max_iter=3000)
    return Pipeline([("features", features), ("clf", clf)])


def load(path: str, weight: float) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["description", "code", "group", "weight"])
    df = pd.read_csv(p, dtype={"code": str}).dropna(subset=["description", "code"])
    df["description"] = df["description"].astype(str).str.strip()
    df["code"] = df["code"].astype(str).str.zfill(3)
    if "group" not in df.columns:
        df["group"] = df["description"]
    df["weight"] = weight
    return df[df["description"].str.len() > 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="train/data/classification_train.csv")
    ap.add_argument("--real", default="train/data/real_lines.csv")
    ap.add_argument("--out", default="models/classification_clf.joblib")
    ap.add_argument("--report", default="models/classification_report.json")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = pd.concat([load(args.data, 1.0), load(args.real, 3.0)], ignore_index=True)
    dropped = df[df["code"].isin(SCENARIO_CODES)]
    if len(dropped):
        print(f"[info] dropping {len(dropped)} rows of scenario-only codes (set from document context, not text)")
    df = df[~df["code"].isin(SCENARIO_CODES)].reset_index(drop=True)
    df["text"] = df["description"].map(normalise)

    X, y, g, w = df["text"].values, df["code"].values, df["group"].values, df["weight"].values
    print(f"Training on {len(X)} rows / {len(set(y))} codes  (real rows: {int((w > 1).sum())})")

    groups_per_class = df.groupby("code")["group"].nunique()
    n_splits = int(min(args.folds, groups_per_class.min()))
    report: dict = {"n_rows": int(len(X)), "n_codes": int(len(set(y)))}

    if n_splits >= 2:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        y_pred = np.empty_like(y)
        top3_hit = np.zeros(len(y), dtype=bool)
        for tr, te in cv.split(X, y, groups=g):
            pipe = build_pipeline()
            pipe.fit(X[tr], y[tr], clf__sample_weight=w[tr])
            proba = pipe.predict_proba(X[te])
            classes = pipe.classes_
            y_pred[te] = classes[proba.argmax(axis=1)]
            top3 = np.argsort(-proba, axis=1)[:, :3]
            top3_hit[te] = [y[i] in classes[top3[k]] for k, i in enumerate(te)]
        rep = classification_report(y, y_pred, output_dict=True, zero_division=0)
        special_true = y != "022"
        special_pred = y_pred != "022"
        gate_f1 = f1_score(special_true, special_pred)
        report.update({
            "cv_folds": n_splits,
            "cv_scope": "group-aware; augmented variants of one phrase stay in one fold",
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro avg"]["f1-score"],
            "weighted_f1": rep["weighted avg"]["f1-score"],
            "special_vs_others_f1": gate_f1,
            "top3_accuracy": float(top3_hit.mean()),
            "per_class": {k: v for k, v in rep.items() if k[:1].isdigit()},
        })
        print(f"\nCross-validated ({n_splits}-fold, group-aware)")
        print(f"  accuracy              {rep['accuracy']:.3f}")
        print(f"  macro F1              {rep['macro avg']['f1-score']:.3f}   <- quote this one")
        print(f"  weighted F1           {rep['weighted avg']['f1-score']:.3f}")
        print(f"  special-vs-others F1  {gate_f1:.3f}")
        print(f"  top-3 accuracy        {top3_hit.mean():.3f}")
        weak = sorted(((k, v["f1-score"], int(v["support"])) for k, v in rep.items() if k[:1].isdigit()),
                      key=lambda t: t[1])[:6]
        print("  weakest classes:", ", ".join(f"{k} (F1 {f:.2f}, n={n})" for k, f, n in weak))
    else:
        report["note"] = "CV impossible: some class has <2 distinct phrases"

    pipe = build_pipeline()
    pipe.fit(X, y, clf__sample_weight=w)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.out)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved model  -> {args.out}\nSaved report -> {args.report}")

    for probe in ["NASI GORENG AYAM", "HP LAPTOP 15 INCH", "UNIFI 300MBPS", "CONSULTATION FEE", "SCALING & POLISHING",
                  "CMD AHA/BHA ACNE CLEANSER 100G", "BADMINTON COURT 2HRS", "PANADOL 10S", "TAKAFUL PREMIUM"]:
        p = pipe.predict_proba([normalise(probe)])[0]
        i = int(np.argmax(p))
        print(f"  {probe!r:36s} -> {pipe.classes_[i]}  ({p[i]*100:.1f}%)")


if __name__ == "__main__":
    main()
