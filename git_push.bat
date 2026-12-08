@echo off
cd E:\PlantVillage
git init
git add src/01_build_metadata.py src/02_diagnose_unmatched.py src/03_build_crop_metadata.py src/04_make_folds.py src/05_extract_features.py src/06_baseline.py src/07_cnn.py
git commit -m "Add ML scripts for PlantVillage analysis"
git remote add origin https://github.com/DakBun/Leaf-.git
git branch -M main
git push -u origin main
echo "Push complete"