from datasets import load_dataset

# Try loading with different config specifiers
try:
    ds = load_dataset('mohanty/PlantVillage', 'color', cache_dir='data/raw')
    print('color config works, splits:', list(ds.keys()))
except Exception as e:
    print(f'color config failed: {type(e).__name__}: {e}')

try:
    ds = load_dataset('mohanty/PlantVillage', 'default', cache_dir='data/raw')
    print('default config works, splits:', list(ds.keys()))
except Exception as e:
    print(f'default config failed: {type(e).__name__}: {e}')

# List all available configs
try:
    from datasets import load_dataset_builder
    b = load_dataset_builder('mohanty/PlantVillage')
    print("builder config_id:", b.config_id)
    print("builder dataset_name:", b.dataset_name)
except Exception as e:
    print(f'builder error: {type(e).__name__}: {e}')