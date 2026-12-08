#!/usr/bin/env python3
# src/02_diagnose_unmatched.py
# ponytail: reuses exact key derivation from 01_build_metadata.py rule (b):
#   fname_suffix = filename split on first '___', take second part;
#   key = os.path.splitext(fname_suffix)[0].lower()
import os, json, pandas as pd

SPLIT_TRAIN = "data/raw/hf_meta/splits/color_train.txt"
SPLIT_TEST = "data/raw/hf_meta/splits/color_test.txt"
LEAF_MAP = "data/raw/hf_meta/leaf_grouping/leaf-map.json"
MATCH_BY_LABEL_CSV = "results/tables/match_by_label.csv"
UNMATCHED_CSV = "results/tables/unmatched_color.csv"

def read_split_file(filepath, split_name):
    entries = []
    with open(filepath, "r", encoding="utf-8") as f:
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
            key_b = os.path.splitext(fname_suffix)[0].lower()
            entries.append({
                "path": line.strip(),
                "split": split_name,
                "label": label,
                "crop": crop,
                "disease": disease,
                "filename": filename,
                "fname_suffix": fname_suffix,
                "key_b": key_b,
            })
    return entries


def main():
    # Load leaf map
    with open(LEAF_MAP, "r", encoding="utf-8") as f:
        leaf_map = json.load(f)

    # Read both splits
    train_entries = read_split_file(SPLIT_TRAIN, "train")
    test_entries = read_split_file(SPLIT_TEST, "test")
    all_entries = train_entries + test_entries
    print(f"Total images: {len(all_entries)} (train={len(train_entries)}, test={len(test_entries)})")

    # Determine matched/unmatched using rule (b) key
    matched_indices = []
    unmatched_indices = []
    for i, e in enumerate(all_entries):
        if e["key_b"] in leaf_map:
            matched_indices.append(i)
        else:
            unmatched_indices.append(i)

    matched_set = set(matched_indices)
    unmatched_set = set(unmatched_indices)

    # 1. Per label: images total, matched, unmatched
    label_stats = {}
    for e in all_entries:
        lbl = e["label"]
        if lbl not in label_stats:
            label_stats[lbl] = {"total": 0, "matched": 0, "unmatched": 0}
        label_stats[lbl]["total"] += 1
        if e["key_b"] in leaf_map:
            label_stats[lbl]["matched"] += 1
        else:
            label_stats[lbl]["unmatched"] += 1

    # Save to CSV
    os.makedirs(os.path.dirname(MATCH_BY_LABEL_CSV), exist_ok=True)
    label_rows = []
    for lbl, stats in label_stats.items():
        label_rows.append({"label": lbl, "total": stats["total"], "matched": stats["matched"], "unmatched": stats["unmatched"]})
    label_df = pd.DataFrame(label_rows)
    label_df.to_csv(MATCH_BY_LABEL_CSV, index=False)
    print(f"Saved label stats to {MATCH_BY_LABEL_CSV}")
    print(label_df.sort_values("unmatched", ascending=False).head(20).to_string(index=False))

    # Print 15 labels with most unmatched
    sorted_labels = sorted(label_stats.items(), key=lambda x: x[1]["unmatched"], reverse=True)
    print(f"\nTop 15 labels by unmatched count:")
    for i, (lbl, stats) in enumerate(sorted_labels[:15]):
        print(f"  {i+1}. {lbl}: total={stats['total']}, matched={stats['matched']}, unmatched={stats['unmatched']}")

    # 2. For the 8 labels with most unmatched: 5 unmatched + 5 matched examples
    top8_labels = [lbl for lbl, _ in sorted_labels[:8]]
    print(f"\nTop 8 labels by unmatched: {top8_labels}")

    for lbl in top8_labels:
        lbl_entries = [e for e in all_entries if e["label"] == lbl]
        lbl_matched = [e for e in lbl_entries if e["key_b"] in leaf_map]
        lbl_unmatched = [e for e in lbl_entries if e["key_b"] not in leaf_map]

        print(f"\n=== Label: {lbl} (total={len(lbl_entries)}, matched={len(lbl_matched)}, unmatched={len(lbl_unmatched)}) ===")

        print("  5 example unmatched filenames:")
        for e in lbl_unmatched[:5]:
            print(f"    {e['filename']}")

        print("  5 example matched filenames (if any):")
        if lbl_matched:
            for e in lbl_matched[:5]:
                print(f"    {e['filename']}")
        else:
            print("    (no matched images for this label)")

    # 3. Save every unmatched image path to unmatched_color.csv
    os.makedirs(os.path.dirname(UNMATCHED_CSV), exist_ok=True)
    unmatched_paths = [all_entries[i]["path"] for i in unmatched_set]
    unmatched_df = pd.DataFrame({"path": unmatched_paths})
    unmatched_df.to_csv(UNMATCHED_CSV, index=False)
    print(f"\nSaved {len(unmatched_paths)} unmatched paths to {UNMATCHED_CSV}")

    # 4. How many unmatched filenames contain no '___' at all
    unmatched_no_underscore = sum(1 for i in unmatched_set if "___" not in all_entries[i]["filename"])
    print(f"\nUnmatched filenames with no '___' at all: {unmatched_no_underscore}")

    # 5. Key collisions: map keys matched by >1 image
    key_to_indices = {}
    for i, e in enumerate(all_entries):
        k = e["key_b"]
        if k in leaf_map:
            if k not in key_to_indices:
                key_to_indices[k] = []
            key_to_indices[k].append(i)

    colliding_keys = {k: idxs for k, idxs in key_to_indices.items() if len(idxs) > 1}
    num_colliding_keys = len(colliding_keys)
    print(f"\nKey collisions (map keys matched by >1 image): {num_colliding_keys}")

    # Among colliding keys, how many have map value with >1 entry
    colliding_with_multi_val = sum(1 for k, idxs in key_to_indices.items() if len(idxs) > 1 and len(leaf_map[k]) > 1)
    print(f"Among colliding keys, with >1 map value entry: {colliding_with_multi_val}")

    print("\n10 examples of colliding keys:")
    checked = 0
    for k, idxs in key_to_indices.items():
        if len(idxs) > 1:
            paths = [all_entries[j]["filename"] for j in idxs]
            val = leaf_map[k]
            print(f"  key='{k}'")
            print(f"    image paths: {paths}")
            print(f"    map value: {val}")
            checked += 1
        if checked >= 10:
            break

    # After section 5: also print map value statistics
    # (i) how many map values (over the whole map) have more than one entry
    map_vals_with_multi = sum(1 for v in leaf_map.values() if isinstance(v, list) and len(v) > 1)
    print(f"\nMap values with more than one entry: {map_vals_with_multi}")

    # (ii) among matched images, how many have a map value list that contains
    # more than one DISTINCT class name
    matched_distinct_classes = 0
    for i in matched_indices:
        e = all_entries[i]
        val = leaf_map[e["key_b"]]
        if isinstance(val, list) and len(val) > 1:
            classes = set()
            for entry in val:
                cls = entry.split(":::")[0] if ":::" in entry else entry
                classes.add(cls)
            if len(classes) > 1:
                matched_distinct_classes += 1
    print(f"Matched images with >1 distinct class in map value: {matched_distinct_classes}")

    # 6. For matched images only: map-value class name different from folder name
    # Count as mismatched only if NONE of the entries in the map value list
    # has a class name (part before ':::') equal to the image's folder name
    mismatched = []
    for i in matched_indices:
        e = all_entries[i]
        val = leaf_map[e["key_b"]]
        if isinstance(val, list) and len(val) > 0:
            # Check if ANY entry in the list has a class matching the folder name
            any_match = False
            for entry in val:
                map_class = entry.split(":::")[0] if ":::" in entry else entry
                if map_class == e["label"]:
                    any_match = True
                    break
            # Count as mismatched only if NONE matched
            if not any_match:
                mismatched.append(i)

    print(f"\nMatched images with map-value class != folder name (none match): {len(mismatched)}")
    print("10 examples:")
    for i in mismatched[:10]:
        e = all_entries[i]
        val = leaf_map[e["key_b"]]
        print(f"  filename={e['filename']}, folder={e['label']}, map value list={val}")

    # 7. Map keys never matched by any image
    all_matched_keys = set(key_to_indices.keys())
    unmatched_keys = [k for k in leaf_map.keys() if k not in all_matched_keys]
    print(f"\nMap keys never matched by any image: {len(unmatched_keys)}")
    print("10 example keys:")
    for k in unmatched_keys[:10]:
        print(f"  '{k}'")

    print("\n--- Done ---")

if __name__ == "__main__":
    main()