#!/usr/bin/env python3
# src/03_build_crop_metadata.py
import os, sys, json, argparse, pandas as pd

SPLIT_TRAIN = "data/raw/hf_meta/splits/color_train.txt"
SPLIT_TEST = "data/raw/hf_meta/splits/color_test.txt"
LEAF_MAP = "data/raw/hf_meta/leaf_grouping/leaf-map.json"


def read_split_file(filepath, split_name):
    entries = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace("\\", "/").split("/")
            if len(parts) < 4:
                continue
            entries.append({"path": line.strip(), "split": split_name, "label": parts[2], "filename": parts[-1]})
    return entries


def derive_key(filename):
    p = filename.split("___", 1)
    s = p[1] if len(p) > 1 else filename
    return os.path.splitext(s)[0].lower()


def process_crop(crop, aliases):
    train = read_split_file(SPLIT_TRAIN, "train")
    test = read_split_file(SPLIT_TEST, "test")

    all_labels = set()
    for e in train + test:
        l = e["label"].split("___")[0] if "___" in e["label"] else e["label"]
        all_labels.add(l)
    if crop not in all_labels:
        print(f"Error: '{crop}' not valid. Valid: {sorted(all_labels)}")
        sys.exit(2)

    # filter: keep only entries whose label prefix == crop
    train = [e for e in train if e["label"].split("___")[0] == crop]
    test = [e for e in test if e["label"].split("___")[0] == crop]

    with open(LEAF_MAP, "r", encoding="utf-8") as f:
        lm = json.load(f)

    results = []

    for entries in [train, test]:
        sp = "train" if entries is train else "test"
        for e in entries:
            key = derive_key(e["filename"])
            ents = lm.get(key, [])
            matching = []
            for en in ents:
                if isinstance(en, str) and ":::" in en:
                    ec = en.split(":::")[0]
                    # use full folder label, not just prefix
                    dm = ec == e["label"]
                    am = aliases.get(ec) == e["label"] if aliases else False
                    if dm or am:
                        matching.append(en)
            if key not in lm:
                status = "no_key"
            elif not matching:
                status = "no_class_match"
            elif len(matching) == 1:
                status = "ok"
            else:
                status = "ambiguous"
            lid = ""
            if status == "ok" and matching:
                entry = matching[0]
                cls, grp = entry.split(":::", 1)
                lid = f"{cls}:::{grp}"
            results.append({"path": e["path"], "split": sp, "label": e["label"], "key": key, "leaf_id": lid, "status": status})

    # metadata CSV
    os.makedirs("data/splits", exist_ok=True)
    mc = ["path", "split", "label", "key", "leaf_id", "status"]
    mr = [[r[c] for c in mc] for r in results]
    pd.DataFrame(mr, columns=mc).to_csv(f"data/splits/metadata_{crop}.csv", index=False)
    print(f"Saved data/splits/metadata_{crop}.csv")

    # per-label CSV
    ls = {}
    for r in results:
        lbl = r["label"]
        if lbl not in ls:
            ls[lbl] = {"images": 0, "ok": 0, "no_key": 0, "no_class_match": 0, "ambiguous": 0, "lid_set": set(), "train": 0, "test": 0}
        s = ls[lbl]
        s["images"] += 1
        s[status_name(r["status"])] += 1
        if r["leaf_id"]:
            s["lid_set"].add(r["leaf_id"])
        if r["split"] == "train":
            s["train"] += 1
        else:
            s["test"] += 1
    lr = []
    for lbl, s in ls.items():
        lr.append({"label": lbl, "images": s["images"], "ok": s["ok"], "no_key": s["no_key"], "no_class_match": s["no_class_match"], "ambiguous": s["ambiguous"], "unique_leaf_id": len(s["lid_set"]), "train_images": s["train"], "test_images": s["test"]})
    ldf = pd.DataFrame(lr)
    os.makedirs("results/tables", exist_ok=True)
    ldf.to_csv(f"results/tables/leaf_{crop}.csv", index=False)
    print(f"Saved results/tables/leaf_{crop}.csv")
    print(ldf.to_string(index=False))

    # status counts
    sc = {}
    for r in results:
        s = r["status"]
        sc[s] = sc.get(s, 0) + 1
    print(f"Status counts: {sc}")

    # Print alias dict used (or "no aliases")
    if aliases:
        print(f"Aliases used: {aliases}")
    else:
        print("No aliases")

    # ... [the rest of process_crop continues] ...

    # leakage check
    ok_train = [r["leaf_id"] for r in results if r["split"] == "train" and r["status"] == "ok" and r["leaf_id"]]
    ok_test = [r["leaf_id"] for r in results if r["split"] == "test" and r["status"] == "ok" and r["leaf_id"]]
    print(f"OK rows: train={len(ok_train)}, test={len(ok_test)}")
    if len(ok_train) == 0 or len(ok_test) == 0:
        print("WARNING: Leakage check not meaningful without ok rows in both train and test; exiting with code 3")
        sys.exit(3)
    shared = set(ok_train) & set(ok_test)
    print(f"Leakage check: {len(shared)} shared leaf_ids")
    if shared:
        shared_list = list(shared)[:10]
        print(f"First 10: {shared_list}")
        sys.exit(1)
    print("OK: No leakage.")

    # (label, key) in both
    tp = set((r["label"], r["key"]) for r in results if r["split"] == "train")
    tst = set((r["label"], r["key"]) for r in results if r["split"] == "test")
    sp = tp & tst
    print(f"(label, key) in both: {len(sp)}")
    if sp:
        for p in sorted(sp)[:10]:
            print(f"  {p}")

    print("--- Done ---")


def status_name(s):
    return {"no_key": "no_key", "no_class_match": "no_class_match", "ok": "ok", "ambiguous": "ambiguous"}[s]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", required=True)
    parser.add_argument("--alias", action="append", default=[])
    args = parser.parse_args()
    aliases = {}
    for a in args.alias:
        if "=" in a:
            k, v = a.split("=", 1)
            aliases[k.strip()] = v.strip()
    process_crop(args.crop, aliases)