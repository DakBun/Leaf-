#!/usr/bin/env python3
# src/06_baseline.py
# ponytail: fixed hyperparameters, no tuning; upgrade = same-budget grid search inside the training folds
import os, sys, argparse
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FOLDS_PATH = "data/splits/folds_Apple.csv"
FEATURES_PATH = "data/features/features_Apple.csv"
RUNS_DIR = "results/runs"
SEEDS = [0, 1, 2]
FOLDS = [0, 1, 2]
MODELS = ["svm", "rf"]


def make_model(name, seed):
    if name == "svm":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        ])
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


def score(y_true, y_pred, labels):
    row = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for lab, v in zip(labels, per):
        row[f"f1_{lab}"] = v
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="also evaluate on the official test set")
    args = parser.parse_args()

    folds = pd.read_csv(FOLDS_PATH, encoding="utf-8")
    feats = pd.read_csv(FEATURES_PATH, encoding="utf-8")
    df = folds.merge(feats, on="path", how="inner")
    if len(df) != len(folds):
        print(f"ERROR: merged rows {len(df)} != folds rows {len(folds)}")
        sys.exit(1)
    feat_cols = [c for c in feats.columns if c != "path"]
    if len(feat_cols) != 64:
        print(f"ERROR: expected 64 feature columns, got {len(feat_cols)}")
        sys.exit(1)
    if not np.isfinite(df[feat_cols].to_numpy(dtype=float)).all():
        print("ERROR: NaN or infinite feature values")
        sys.exit(1)

    labels = sorted(df["label"].unique())
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Rows: train={len(train)}, test={len(test)}; features={len(feat_cols)}; labels={labels}")
    os.makedirs(RUNS_DIR, exist_ok=True)

    # Cross-validation inside the official train set (test set untouched)
    rows = []
    for seed in SEEDS:
        col = f"fold_seed{seed}"
        for fold in FOLDS:
            val = train[train[col] == fold]
            trn = train[train[col] != fold]
            shared = set(trn["leaf_id"]) & set(val["leaf_id"])
            if shared:
                print(f"ERROR: {len(shared)} leaf_id shared (seed={seed}, fold={fold})")
                sys.exit(1)
            for name in MODELS:
                model = make_model(name, seed)
                model.fit(trn[feat_cols].to_numpy(dtype=float), trn["label"])
                pred = model.predict(val[feat_cols].to_numpy(dtype=float))
                row = {"model": name, "seed": seed, "fold": fold,
                       "n_train": len(trn), "n_val": len(val)}
                row.update(score(val["label"], pred, labels))
                rows.append(row)
                print(f"  {name} seed={seed} fold={fold}: acc={row['accuracy']:.4f} macro_f1={row['macro_f1']:.4f}")
    cv = pd.DataFrame(rows)
    cv.to_csv(os.path.join(RUNS_DIR, "baseline_cv.csv"), index=False)
    print(f"\nSaved {len(cv)} CV runs to {RUNS_DIR}/baseline_cv.csv")
    print("\nCV summary over 9 runs per model (mean / std):")
    print(cv.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())
    print("\nMean per-class F1 over 9 runs:")
    print(cv.groupby("model")[[f"f1_{l}" for l in labels]].mean().round(4).T.to_string())

    if not args.test:
        print("\nTest set not used")
        sys.exit(0)

    # Official test set: only when --test is given; no hyperparameter is changed from these results
    trows, preds = [], []
    for seed in SEEDS:
        for name in MODELS:
            model = make_model(name, seed)
            model.fit(train[feat_cols].to_numpy(dtype=float), train["label"])
            pred = model.predict(test[feat_cols].to_numpy(dtype=float))
            row = {"model": name, "seed": seed, "n_train": len(train), "n_test": len(test)}
            row.update(score(test["label"], pred, labels))
            trows.append(row)
            preds.append(pd.DataFrame({"model": name, "seed": seed, "path": test["path"],
                                       "y_true": test["label"], "y_pred": pred}))
    tdf = pd.DataFrame(trows)
    tdf.to_csv(os.path.join(RUNS_DIR, "baseline_test.csv"), index=False)
    pd.concat(preds, ignore_index=True).to_csv(os.path.join(RUNS_DIR, "baseline_test_preds.csv"), index=False)
    print(f"\nSaved {len(tdf)} test runs")
    print("\nTest summary over 3 seeds (mean / std):")
    print(tdf.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4).to_string())
    sys.exit(0)


if __name__ == "__main__":
    main()
