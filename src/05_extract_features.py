#!/usr/bin/env python3
# src/05_extract_features.py
# ponytail: features per image: HSV histogram + LBP + GLCM [+ HOG]; robust error exit
import os, sys, argparse, time
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog
from skimage import color

METADATA_PATH = "data/splits/folds_Apple.csv"
FEATURES_PATH = "data/features/features_Apple.csv"
FEATURES_PATH_HOG = "data/features/features_Apple_hog.csv"


def load_image(path):
    """Load image with Pillow, convert to RGB, resize to 128x128 BILINEAR.
    Returns numpy array or None on failure."""
    try:
        img = Image.open(os.path.join("data", path))
        img = img.convert("RGB")
        img = img.resize((128, 128), Image.BILINEAR)
        return np.array(img)
    except Exception:
        return None


def extract_color_histogram(img):
    """HSV histogram: 16 bins per channel, normalized to sum 1.
    Returns 48-element array."""
    hsv = color.rgb2hsv(img)
    hist = []
    for ch in range(3):
        h = np.histogram(hsv[:, :, ch], bins=16, range=(0, 1))[0]
        hist.append(h / h.sum())
    return np.concatenate(hist)


def extract_lbp(img_gray):
    """LBP: P=8, R=1, uniform method; histogram 10 bins over 0..9, normalized.
    Returns 10-element array."""
    lbp = local_binary_pattern(img_gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 9))
    hist = hist.astype(float)
    return hist / hist.sum()


def extract_glcm(img_gray):
    """GLCM: quantize to 32 levels, distances=[1], angles=[0,pi/4,pi/2,3pi/4],
    symmetric=True, normed=True; average 6 properties over angles.
    Returns 6-element array: contrast, dissimilarity, homogeneity, energy, correlation, ASM."""
    img_quant = (img_gray // 8).astype(int)
    glcm = graycomatrix(img_quant, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=32, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    features = []
    for prop in props:
        arr = graycoprops(glcm, prop).mean()
        features.append(float(arr))
    return np.array(features)


def extract_hog(img_gray):
    """HOG: orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2).
    Returns flattened array length 9*((128/16)*(128/16))*((2-1+1)*(2-1+1)).."""
    fd = hog(img_gray, orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), block_norm="L2-Hybrid")
    return fd


def main():
    parser = argparse.ArgumentParser(description="Extract features from PlantVillage images")
    parser.add_argument("--hog", action="store_true", help="Include HOG features")
    args = parser.parse_args()

    # Load metadata
    df = pd.read_csv(METADATA_PATH, encoding="utf-8")

    # Prepare feature column names
    color_cols = [f"color_h{i}" for i in range(16)] + [f"color_s{i}" for i in range(16)] + [f"color_v{i}" for i in range(16)]
    lbp_cols = [f"lbp{i}" for i in range(10)]
    glcm_cols = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy",
                 "glcm_correlation", "glcm_asm"]
    if args.hog:
        hog_cols = [f"hog{i}" for i in range(int((128/16)*(128/16)*9))]  # will compute actual size
    else:
        hog_cols = []

    all_cols = color_cols + lbp_cols + glcm_cols + (hog_cols if args.hog else [])

    # Load images and extract features
    start = time.time()
    features_list = []
    failed_paths = []

    for idx, row in df.iterrows():
        path = row["path"]
        img = load_image(path)
        if img is None:
            failed_paths.append(path)
            continue

        img_gray = (color.rgb2gray(img) * 255).astype(np.uint8)

        feat = []
        feat.extend(extract_color_histogram(img))
        feat.extend(extract_lbp(img_gray))
        feat.extend(extract_glcm(img_gray))
        if args.hog:
            feat.extend(extract_hog(img_gray))

        features_list.append(feat)

    # Build features DataFrame
    n_images = len(features_list)
    n_features = len(all_cols)
    features_array = np.zeros((n_images, n_features))
    for i, feat in enumerate(features_list):
        features_array[i, :len(feat)] = feat

    features_df = pd.DataFrame(features_array, columns=all_cols)
    features_df.insert(0, "path", df["path"].values)

    # Check for NaN/inf
    nan_count = np.isnan(features_array).sum()
    inf_count = np.isinf(features_array).sum()
    total_nan_inf = nan_count + inf_count

    elapsed = time.time() - start

    print(f"Images processed: {n_images}")
    print(f"Features per image: {n_features}")
    print(f"Total features: {n_images * n_features}")
    print(f"NaN values: {nan_count}")
    print(f"Infinite values: {inf_count}")
    print(f"Elapsed time: {elapsed:.2f}s")

    if failed_paths:
        print(f"Failed to open {len(failed_paths)} images (first 10):")
        for p in failed_paths[:10]:
            print(f"  {p}")
        sys.exit(1)

    if total_nan_inf > 0:
        print(f"NaN/infinite values detected ({total_nan_inf}); exiting with code 1")
        sys.exit(1)

    # Output
    hog_suffix = "_hog" if args.hog else ""
    out_path = FEATURES_PATH_HOG if args.hog else FEATURES_PATH
    features_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")

    print(f"Done.")


if __name__ == "__main__":
    main()