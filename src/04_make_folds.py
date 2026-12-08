#!/usr/bin/env python3
# src/04_make_folds.py
# ponytail: paths hardcoded for Apple; upgrade = add --crop and derive paths from it
import os, sys, argparse
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

METADATA_PATH = "data/splits/metadata_Apple.csv"
FOLDS_PATH = "data/splits/folds_Apple.csv"
SEEDS = [0, 1, 2]
N_SPLITS = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drop-label", action="append", default=[])
    args = parser.parse_args()

    df = pd.read_csv(METADATA_PATH, encoding="utf-8")
    df = df[df["status"] == "ok"]
    df = df[~df["label"].isin(args.drop_label)]
    df = df[["path", "split", "label", "leaf_id"]].reset_index(drop=True)

    if df["leaf_id"].isna().any():
        print("ERROR: some 'ok' rows have an empty leaf_id")
        sys.exit(3)
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        print(f"ERROR: empty split (train={len(train)}, test={len(test)})")
        sys.exit(3)
    print(f"Rows: train={len(train)}, test={len(test)}; "
          f"leaves: train={train['leaf_id'].nunique()}, test={test['leaf_id'].nunique()}")

    # Official test rows are never used to build folds: fold = -1 for every seed.
    for seed in SEEDS:
        col = f"fold_seed{seed}"
        train[col] = -1
        test[col] = -1
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(sgkf.split(train, train["label"], train["leaf_id"])):
            train.loc[val_idx, col] = fold

    os.makedirs(os.path.dirname(FOLDS_PATH), exist_ok=True)
    pd.concat([train, test], ignore_index=True).to_csv(FOLDS_PATH, index=False)
    print(f"Saved {FOLDS_PATH}")

    all_ok = True
    labels = set(df["label"])

    # a, b: per seed and fold
    for seed in SEEDS:
        col = f"fold_seed{seed}"
        for f in range(N_SPLITS):
            val = train[train[col] == f]
            trn = train[train[col] != f]
            shared = set(val["leaf_id"]) & set(trn["leaf_id"])
            print(f"[a] seed={seed} fold={f}: val={len(val)} trn={len(trn)} shared leaf_id={len(shared)}")
            if shared:
                all_ok = False
            for part, part_df in (("train", trn), ("val", val)):
                miss = labels - set(part_df["label"])
                if miss:
                    print(f"[b] MISSING seed={seed} fold={f} part={part}: {sorted(miss)}")
                    all_ok = False

    # c: official train vs official test
    shared_tt = set(train["leaf_id"]) & set(test["leaf_id"])
    print(f"[c] shared leaf_id between official train and test: {len(shared_tt)}")
    if shared_tt:
        all_ok = False

    # d: fold values
    for seed in SEEDS:
        col = f"fold_seed{seed}"
        good_train = train[col].isin(range(N_SPLITS)).all()
        good_test = (test[col] == -1).all()
        print(f"[d] seed={seed}: train folds valid={good_train}, test all -1={good_test}")
        if not (good_train and good_test):
            all_ok = False

    # validation images per label, per seed and fold
    for seed in SEEDS:
        col = f"fold_seed{seed}"
        print(f"\nValidation images per label, seed={seed}:")
        print(train.groupby(["label", col]).size().unstack(fill_value=0).to_string())

    if not all_ok:
        print("\nFAILED")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()