#!/usr/bin/env python3
# src/01_build_metadata.py
# ponytail: ceiling = leaf-map.json key matching via filename suffix;
#   upgrade path = add prefix-aware matching / regex key derivation
import os, json, pandas as pd
from collections import Counter, defaultdict

SPLIT_TRAIN = "data/raw/hf_meta/splits/color_train.txt"
SPLIT_TEST = "data/raw/hf_meta/splits/color_test.txt"
LEAF_MAP = "data/raw/hf_meta/leaf_grouping/leaf-map.json"
OUTPUT_CSV = "data/splits/metadata_color.csv"
CROP_COUNTS_CSV = "results/tables/crop_counts.csv"


def read_split_file(filepath, split_name):
    entries = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            path_parts = line.replace("\\", "/").split("/")
            if len(path_parts) < 4:
                continue
            folder_name = path_parts[2]
            filename = path_parts[-1]
            crop_parts = folder_name.split("___", 1)
            crop = crop_parts[0] if len(crop_parts) > 0 else None
            disease = crop_parts[1] if len(crop_parts) > 1 else None
            label = folder_name
            fname_parts = filename.split("___", 1)
            fname_suffix = fname_parts[1] if len(fname_parts) > 1 else filename
            entries.append({
                "path": line.strip(),
                "split": split_name,
                "label": label,
                "crop": crop,
                "disease": disease,
                "filename": filename,
                "fname_suffix": fname_suffix,
                "fname_stem_no_ext": os.path.splitext(filename)[0],
                "fname_suffix_no_ext": os.path.splitext(fname_suffix)[0],
            })
    return entries


def try_key_rules(entries, leaf_map):
    """Try 4 key rules and return counts of images that match a key for each rule."""
    rules = [
        ("(a) suffix no ext", lambda e: e["fname_suffix_no_ext"]),
        ("(b) suffix lowercased", lambda e: e["fname_suffix_no_ext"].lower()),
        ("(c) stem no ext", lambda e: e["fname_stem_no_ext"]),
        ("(d) stem lowercased", lambda e: e["fname_stem_no_ext"].lower()),
    ]
    counts = {}
    matched_indices = {}
    for rule_name, key_func in rules:
        matched = []
        for i, e in enumerate(entries):
            key = key_func(e)
            if key in leaf_map:
                matched.append(i)
        counts[rule_name] = len(matched)
        matched_indices[rule_name] = matched
    return counts, matched_indices


def extract_leaf_id(fname_suffix_no_ext, leaf_map):
    """Extract leaf_id = class:::group from leaf_map using the given key."""
    key = fname_suffix_no_ext
    if key in leaf_map:
        val = leaf_map[key]
        if val and isinstance(val, list) and len(val) > 0:
            entry_str = val[0]
            if ":::" in entry_str:
                cls, group = entry_str.split(":::", 1)
                return f"{cls.strip()}:::{group.strip()}"
    return None


def main():
    # Load leaf map
    if not os.path.exists(LEAF_MAP):
        print(f"ERROR: leaf-map.json not found at {LEAF_MAP}")
        return
    with open(LEAF_MAP, "r") as f:
        leaf_map = json.load(f)

    # Read split files
    train_entries = read_split_file(SPLIT_TRAIN, "train")
    test_entries = read_split_file(SPLIT_TEST, "test")
    print(f"Train entries: {len(train_entries)}, Test entries: {len(test_entries)}")

    # Try key rules
    counts, matched_indices = try_key_rules(train_entries + test_entries, leaf_map)
    print("\nKey rule match counts:")
    for k, v in counts.items():
        print(f"  {k}: {v} images match a key in leaf-map.json")

    # Check which rule matches EVERY image
    chosen_rule = None
    for k, v in counts.items():
        if v == len(train_entries + test_entries):
            chosen_rule = k
            break

    if chosen_rule is None:
        print("\nNO RULE matches all images. Printing report:")
        for k, v in counts.items():
            print(f"  {k}: {v}/{len(train_entries + test_entries)} matched")
        return

    print(f"\nChosen rule: {chosen_rule} matches all {len(train_entries + test_entries)} images")

    # Extract leaf_id for all entries
    for i, e in enumerate(train_entries + test_entries):
        leaf_id = extract_leaf_id(e["fname_suffix_no_ext"], leaf_map)
        if leaf_id:
            if i < len(train_entries):
                train_entries[i]["leaf_id"] = leaf_id
            else:
                test_entries[i - len(train_entries)]["leaf_id"] = leaf_id
        else:
            if i < len(train_entries):
                train_entries[i]["leaf_id"] = None
            else:
                test_entries[i - len(train_entries)]["leaf_id"] = None
            print(f"WARNING: Could not extract leaf_id for entry {i}")

    # --- Save metadata CSV ---
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    rows = []
    for e in train_entries:
        rows.append({
            "path": e["path"],
            "split": "train",
            "label": e["label"],
            "crop": e["crop"],
            "disease": e["disease"],
            "leaf_id": e.get("leaf_id"),
        })
    for e in test_entries:
        rows.append({
            "path": e["path"],
            "split": "test",
            "label": e["label"],
            "crop": e["crop"],
            "disease": e["disease"],
            "leaf_id": e.get("leaf_id"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved metadata CSV to {OUTPUT_CSV} with {len(df)} rows")

    # --- Leakage check ---
    train_leaf_ids = set(e["leaf_id"] for e in train_entries if e["leaf_id"])
    test_leaf_ids = set(e["leaf_id"] for e in test_entries if e["leaf_id"])
    shared = train_leaf_ids & test_leaf_ids
    print(f"\nLeakage check: leaf_id shared between train and test: {len(shared)}")
    if shared:
        shared_list = list(shared)[:10]
        print(f"First 10 shared leaf_ids: {shared_list}")
    if len(shared) != 0:
        print("ERROR: Non-zero leaf_id leakage between train and test!")
        exit(1)
    else:
        print("OK: No leaf_id leakage between train and test.")

    # --- Per-crop counts ---
    all_crops = sorted(set(
        [e["crop"] for e in train_entries if e["crop"]]
        + [e["crop"] for e in test_entries if e["crop"]]
    ))

    crop_rows = []
    for crop in all_crops:
        tc = [e for e in train_entries if e["crop"] == crop]
        te = [e for e in test_entries if e["crop"] == crop]
        crop_rows.append({
            "crop": crop,
            "train_images": len(tc),
            "train_unique_leaves": len(set(e["leaf_id"] for e in tc if e.get("leaf_id"))),
            "test_images": len(te),
            "test_unique_leaves": len(set(e["leaf_id"] for e in te if e.get("leaf_id"))),
        })

    crop_df = pd.DataFrame(crop_rows)
    os.makedirs(os.path.dirname(CROP_COUNTS_CSV), exist_ok=True)
    crop_df.to_csv(CROP_COUNTS_CSV, index=False)
    print(f"\nPer-crop counts saved to {CROP_COUNTS_CSV}:")
    print(crop_df.to_string(index=False))

    # Print summary
    print(f"\n=== Summary ===")
    print(f"Total images: {len(train_entries + test_entries)}")
    print(f"Train: {len(train_entries)}, Test: {len(test_entries)}")
    print(f"Unique crops: {len(all_crops)}")
    print(f"Images with leaf_id: {sum(1 for e in train_entries + test_entries if e.get('leaf_id'))}")

if __name__ == "__main__":
    main()