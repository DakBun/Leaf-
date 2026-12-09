#!/usr/bin/env python3
# src/08_stats.py
# ponytail: leaf-cluster bootstrap + exact McNemar on the official test set; upgrade = also bootstrap over training folds
import os, sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE_PREDS = "results/runs/baseline_test_preds.csv"
CNN_PREDS = "results/runs/cnn_test_preds.csv"
FOLDS_PATH = "data/splits/folds_Apple.csv"
OUT_DIR = "results/tables"
MODELS = ["svm", "rf", "cnn_small"]
PAIRS = [("cnn_small", "rf"), ("cnn_small", "svm"), ("rf", "svm")]


def metrics(y, p, w, k):
    cm = np.bincount(y * k + p, weights=w, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return np.array([tp.sum() / cm.sum(), f1.mean()])


def fail(msg):
    print("ERROR:", msg)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()

    preds = pd.concat([pd.read_csv(BASE_PREDS, encoding="utf-8"),
                       pd.read_csv(CNN_PREDS, encoding="utf-8")], ignore_index=True)
    folds = pd.read_csv(FOLDS_PATH, encoding="utf-8")
    leaf_of = folds.loc[folds["split"] == "test"].set_index("path")["leaf_id"]

    for m in MODELS:
        if m not in set(preds["model"]):
            fail(f"model '{m}' not found in prediction files")
    names = sorted(preds["y_true"].unique())
    code = {nm: i for i, nm in enumerate(names)}
    k = len(names)
    seeds = sorted(int(v) for v in preds["seed"].unique())

    ref = preds[(preds["model"] == MODELS[0]) & (preds["seed"] == seeds[0])].sort_values("path")
    paths = ref["path"].to_numpy()
    y = ref["y_true"].map(code).to_numpy()
    leaf_idx, leaves = pd.factorize(leaf_of.reindex(paths))
    if (leaf_idx < 0).any():
        fail("some test images have no leaf_id in folds_Apple.csv")
    n, L = len(paths), len(leaves)
    P = {}
    for m in MODELS:
        for s in seeds:
            d = preds[(preds["model"] == m) & (preds["seed"] == s)].sort_values("path")
            if len(d) != n or not (d["path"].to_numpy() == paths).all():
                fail(f"paths differ for model={m} seed={s}")
            if not (d["y_true"].map(code).to_numpy() == y).all():
                fail(f"y_true differs for model={m} seed={s}")
            P[(m, s)] = d["y_pred"].map(code).to_numpy()
    print(f"Test images={n}, test leaves={L}, classes={names}, seeds={seeds}, bootstrap B={args.B}")
    for m in MODELS:
        print(f"  errors {m}: " + ", ".join(f"seed{s}={int((P[(m, s)] != y).sum())}" for s in seeds))

    def stat(m, w):  # mean over seeds of [accuracy, macro-F1]
        return np.mean([metrics(y, P[(m, s)], w, k) for s in seeds], axis=0)

    est = {m: stat(m, np.ones(n)) for m in MODELS}
    rng = np.random.default_rng(12345)
    boot = {m: np.zeros((args.B, 2)) for m in MODELS}
    for b in range(args.B):
        w = np.bincount(rng.integers(0, L, L), minlength=L)[leaf_idx].astype(float)
        for m in MODELS:
            boot[m][b] = stat(m, w)

    rows = []
    for m in MODELS:
        lo, hi = np.percentile(boot[m], [2.5, 97.5], axis=0)
        for j, met in enumerate(["accuracy", "macro_f1"]):
            rows.append({"comparison": m, "metric": met, "estimate": est[m][j], "ci_low": lo[j], "ci_high": hi[j]})
    for a, bm in PAIRS:
        diff = boot[a] - boot[bm]
        lo, hi = np.percentile(diff, [2.5, 97.5], axis=0)
        for j, met in enumerate(["accuracy", "macro_f1"]):
            rows.append({"comparison": f"{a} - {bm}", "metric": met, "estimate": est[a][j] - est[bm][j],
                         "ci_low": lo[j], "ci_high": hi[j]})
    tab = pd.DataFrame(rows)
    print("\nMean over seeds with 95% leaf-cluster bootstrap CI:")
    print(tab.round(4).to_string(index=False))

    mrows = []
    for a, bm in PAIRS:
        for s in seeds:
            ra, rb = P[(a, s)] == y, P[(bm, s)] == y
            only_a, only_b = int((ra & ~rb).sum()), int((~ra & rb).sum())
            nd = only_a + only_b
            pval = 1.0 if nd == 0 else float(binomtest(min(only_a, only_b), nd, 0.5).pvalue)
            mrows.append({"a": a, "b": bm, "seed": s, "a_right_b_wrong": only_a,
                          "a_wrong_b_right": only_b, "exact_p": pval})
    mc = pd.DataFrame(mrows)
    print("\nExact McNemar per seed (a_right_b_wrong vs a_wrong_b_right):")
    print(mc.round(4).to_string(index=False))

    os.makedirs(OUT_DIR, exist_ok=True)
    tab.to_csv(os.path.join(OUT_DIR, "test_stats.csv"), index=False)
    mc.to_csv(os.path.join(OUT_DIR, "test_mcnemar.csv"), index=False)
    print(f"\nSaved {OUT_DIR}/test_stats.csv and {OUT_DIR}/test_mcnemar.csv")
    sys.exit(0)


if __name__ == "__main__":
    main()
