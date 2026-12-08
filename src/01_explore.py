# STEP 1: Explore the PlantVillage "color" config dataset
# - Load with cache_dir="data/raw"
# - Read metadata only (extract from file paths to avoid decoding images)
# - Print statistics and save per-crop table

from datasets import load_dataset
import pandas as pd
import os

DATASET_NAME = "mohanty/PlantVillage"
CONFIG = "default"  # maps to "color" internally
CACHE_DIR = "data/raw"

# Load the "default" config (maps to "color" internally)
print(f"Loading dataset {DATASET_NAME} with config '{CONFIG}' and cache_dir='{CACHE_DIR}'...")
dataset = load_dataset(DATASET_NAME, CONFIG, cache_dir=CACHE_DIR)

splits = dataset  # DatasetDict with "train" and "test"

# The dataset has a 'text' column containing file paths like:
# "raw/color/Raspberry___healthy/a37f34f7-022d-461a-8a3d-95f5cd774e35___Mary_HL 9155.JPG"
# We extract metadata from these paths per the plant_village.py generator logic.
train = splits["train"]
test = splits["test"]


def parse_text_column(text_series):
    """Extract label, leaf_id, crop, disease from the 'text' column (file paths)."""
    labels = []
    leaf_ids = []
    crops = []
    diseases = []

    for path in text_series:
        # Path format: raw/color/Raspberry___healthy/a37f34f7-022d-461a-8a3d-95f5cd774e35___Mary_HL 9155.JPG
        parts = path.replace("\\", "/").split("/")
        if len(parts) < 3:
            labels.append(None)
            leaf_ids.append(None)
            crops.append(None)
            diseases.append(None)
            continue

        class_name = parts[2]  # e.g., "Raspberry___healthy" or "Raspberry___Brown_spot"
        sub_parts = class_name.split("___")
        crop = sub_parts[0] if len(sub_parts) > 0 else None
        disease = sub_parts[1] if len(sub_parts) > 1 else "unknown"

        filename = parts[-1] if parts else ""
        base_name = os.path.splitext(filename)[0]
        leaf_id = base_name
        label = class_name

        labels.append(label)
        leaf_ids.append(leaf_id)
        crops.append(crop)
        diseases.append(disease)

    return labels, leaf_ids, crops, diseases


train_labels, train_leaf_ids_ext, train_crops, train_diseases = parse_text_column(train["text"])
test_labels, test_leaf_ids_ext, test_crops, test_diseases = parse_text_column(test["text"])

train = train.add_column("label", train_labels)
train = train.add_column("leaf_id", train_leaf_ids_ext)
train = train.add_column("crop", train_crops)
train = train.add_column("disease", train_diseases)

test = test.add_column("label", test_labels)
test = test.add_column("leaf_id", test_leaf_ids_ext)
test = test.add_column("crop", test_crops)
test = test.add_column("disease", test_diseases)

print(f"\n=== Dataset Statistics ===")
print(f"Features: {train.features}")
print(f"Number of rows in train: {len(train)}")
print(f"Number of rows in test: {len(test)}")
print(f"Total rows (train + test): {len(train) + len(test)}")

train_leaf_id_set = set(train["leaf_id"])
test_leaf_id_set = set(test["leaf_id"])
print(f"Unique leaf_id in train: {len(train_leaf_id_set)}")
print(f"Unique leaf_id in test: {len(test_leaf_id_set)}")

crop_data = []
all_crops = sorted(set(train["crop"]).union(set(test["crop"])))
for crop_value in all_crops:
    train_crop = train.filter(train["crop"] == crop_value)
    test_crop = test.filter(test["crop"] == crop_value)
    train_leaves = set(train_crop["leaf_id"])
    test_leaves = set(test_crop["leaf_id"])
    crop_data.append({
        "crop": crop_value,
        "train_rows": len(train_crop),
        "train_unique_leaves": len(train_leaves),
        "test_rows": len(test_crop),
        "test_unique_leaves": len(test_leaves),
    })

crop_df = pd.DataFrame(crop_data)
print("\n=== Per-Crop Statistics ===")
print(crop_df.to_string(index=False))

crop_df.to_csv("results/tables/crop_counts.csv", index=False)
print(f"\nSaved per-crop table to results/tables/crop_counts.csv")

num_classes = len(set(train["label"]))
print(f"\nNumber of unique classes (label): {num_classes}")

print(f"\n=== Summary ===")
print(f"Train rows: {len(train)}")
print(f"Test rows: {len(test)}")
print(f"Total rows: {len(train) + len(test)}")
print(f"Unique train leaf_ids: {len(train_leaf_id_set)}")
print(f"Unique test leaf_ids: {len(test_leaf_id_set)}")
print(f"Number of classes: {num_classes}")