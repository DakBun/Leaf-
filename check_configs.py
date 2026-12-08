from datasets import load_dataset_builder

b = load_dataset_builder('mohanty/PlantVillage')
print("Config names:", b.config_kwargs if hasattr(b, 'config_kwargs') else 'N/A')
print("Type:", type(b))

# Try to get available configs
try:
    # List all configs
    import subprocess
    result = subprocess.run(['python', '-c', '''
from datasets import load_dataset_builder
b = load_dataset_builder("mohanty/PlantVillage")
print(b.config_kwargs)
'''], capture_output=True, text=True)
    print(result.stdout)
    print(result.stderr)
except Exception as e:
    print(f"Error: {e}")