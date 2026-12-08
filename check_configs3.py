from datasets import load_dataset

# Load the default config
ds = load_dataset('mohanty/PlantVillage', cache_dir='data/raw')
print("Splits:", list(ds.keys()))
print()

for split_name in ds:
    split = ds[split_name]
    print(f"=== {split_name} ===")
    print(f"Number of rows: {len(split)}")
    print(f"Features: {split.features}")
    print(f"First row: {split[0]}")
    print()
    
    # Check unique values
    print(f"Unique labels: {set(split['label'])}")
    print(f"Unique crops: {set(split['crop'])}")
    print(f"Unique leaf_ids count: {len(set(split['leaf_id']))}")
    print()