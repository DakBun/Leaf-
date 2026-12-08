from datasets import Dataset

train = Dataset.from_file('E:/PlantVillage/data/raw/mohanty___plant_village/default/0.0.0/9e97599868962bd0079b8db4b7f1efa9185fa1e7/plant_village-train.arrow')
print('=== TRAIN ===')
print('Number of rows:', len(train))
print('Column names:', train.column_names)
print('Features:', train.features)
print('First row:')
first = train[0]
for k, v in first.items():
    print(f'  {k}: {v} (type: {type(v).__name__})')