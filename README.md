# Dự án Phân loại bệnh lá táo bằng PlantVillage

## Mô tả
Dự án so sánh phương pháp trích xuất đặc trưng thủ công (HSV, LBP, GLCM) với mô hình học sâu SmallCNN cho bài toán phân loại bệnh trên lá táo sử dụng bộ dữ liệu PlantVillage.

## Mục tiêu chính
- So sánh hiệu suất giữa handcrafted features (SVM, RF) và deep learning (SmallCNN)
- Sử dụng group-aware cross-validation (StratifiedGroupKFold) để tránh leakage dữ liệu
- Đánh giá qua các chỉ số: Accuracy, Macro-F1, Bootstrap Confidence Interval, McNemar test

## Cấu trúc thư mục
```text
E:PlantVillage/
├── .gitignore
├── README.md
├── requirements.txt
├── train_info.py
│
├── data/
│   ├── raw/
│   │   ├── color/           ← ảnh lá táo gốc PlantVillage (16 classes)
│   │   ├── hf_meta/         ← metadata từ HuggingFace (leaf-map.json, splits)
│   │   └── mohanty___plant_village/ ← dữ liệu tham khảo
│   │
│   ├── external/
│   │
│   ├── features/            ← file features_Apple.csv (64 đặc trưng/img)
│   │
│   └── splits/
│       ├── metadata_color.csv
│       └── folds_Apple.csv            ← các fold assignments
│
├── src/
│   ├── 01_build_metadata.py      ← đọc dữ liệu, tạo metadata, check leakage
│   ├── 02_diagnose_unmatched.py  ← phân tích matched/unmatched
│   ├── 03_build_crop_metadata.py ← metadata theo từng crop
│   ├── 04_make_folds.py          ← StratifiedGroupKFold (3 seeds × 3 folds)
│   ├── 05_extract_features.py    ← HSV + LBP + GLCM (64 dim)
│   ├── 06_baseline.py            ← SVM + Random Forest CV
│   ├── 07_cnn.py                 ← SmallCNN architecture & training
│   └── 08_stats.py               ← Bootstrap CI + McNemar test
│
├── results/
│   ├── runs/
│   │   ├── baseline_cv.csv       ← 18 runs CV (3 seeds × 3 folds × 2 models)
│   │   ├── cnn_cv.csv            ← 9 runs CV CNN
│   │   ├── cnn_cv_history.csv    ← loss/accuracy qua từng epoch
│   │   ├── baseline_test.csv
│   │   └── cnn_test.csv
│   │
│   └── tables/
│       ├── baseline_output.txt
│       ├── cnn_output.txt
│       ├── cnn_test_output.txt
│       ├── baseline_test_output.txt
│       ├── stats_output.txt
│       ├── diagnose_output.txt
│       ├── folds_output.txt
│       ├── match_by_label.csv
│       ├── features_output.txt
│       ├── leaf_Apple.csv
│       ├── unmatched_color.csv
│       ├── test_stats.csv          ← Bootstrap CI (accuracy & macro-F1)
│       ├── test_mcnemar.csv        ← McNemar test kết quả
│       └── ...
│
│   └── figures/                ← hiện tại trống (chưa có biểu đồ)
│
├── models/                       ← trống (chưa lưu model checkpoint)
│
└── notebooks/                    ← trống
```

## Công nghệ sử dụng
- **Python**: 3.12+
- **Thư viện chính**: numpy, pandas, scikit-learn, scipy, torch, torchvision, PIL, scikit-image, tqdm
- **Mô hình**: SmallCNN (torch.nn.Module), SVM (sklearn.svm.SVC), RandomForest (sklearn.ensemble.RandomForestClassifier)
- **Cross-validation**: StratifiedGroupKFold (sklearn.model_selection)
- **Feature extraction**: HSV histogram (16 bins/ch), LBP (P=8, R=1, uniform), GLCM (32 levels, 4 góc)
- **Normalization**: `(x/255 - 0.5) / 0.5` (fixed, toàn cục)

## Cài đặt
```bash
# Clone repo
git clone https://github.com/DakBun/Leaf-.git
cd Leaf-

# Tạo environment ảo (khuyên dùng)
python -m venv .venv
.\.venv\Scripts\activate

# Cài đặt dependencies
pip install -r requirements.txt
```

## Cách chạy dự án

### 1. Xây dựng metadata và kiểm tra leakage
```bash
python src/01_build_metadata.py
```
*Kết quả: Tạo `data/splits/metadata_color.csv`, kiểm tra leaf_id leakage giữa train/test (mất 0 - kiểm tra pass)*

### 2. Tạo các folds StratifiedGroupKFold
```bash
python src/04_make_folds.py
```
*Kết quả: Tạo `data/splits/folds_Apple.csv`, các kiểm tra validation passed*

### 3. Trích xuất đặc trưng (HSV + LBP + GLCM)
```bash
python src/05_extract_features.py
```
*Kết quả: Tạo `data/features/features_Apple.csv` với 64 features/images*

### 4. Train mô hình Baseline (SVM + Random Forest)
```bash
python src/06_baseline.py
```
*Chạy CV:* `python src/06_baseline.py` (chỉ train CV bên trong tập train)  
*Chạy test set:* `python src/06_baseline.py --test` → lưu kết quả vào `results/runs/baseline_test.csv`

### 5. Train mô hình SmallCNN
```bash
python src/07_cnn.py
```
*Chạy smoke test (2 epochs):* `python src/07_cnn.py --smoke`  
*Train đầy đủ:* `python src/07_cnn.py --epochs 10` (hoặc số epoch mong muốn)  
*Chạy test set:* `python src/07_cnn.py --test`

### 6. Thống kê và kiểm định
```bash
python src/08_stats.py
```
*Kết quả: Tạo `results/tables/test_stats.csv` (bootstrap CI) và `results/tables/test_mcnemar.csv` (McNemar test)*