"""
run_pipeline.py
----------------
Single entry point that runs the entire project end-to-end:

  1. GLCM texture feature analysis (exploratory, classical image processing)
  2. Ablation study: train + evaluate + Grad-CAM for BOTH 'raw' and
     'preprocessed' arms, then compare them

Usage
-----
    python run_pipeline.py                 # runs everything
    python run_pipeline.py --skip-glcm      # skip the GLCM exploratory step
    python run_pipeline.py --glcm-only       # only run the GLCM analysis

Before running: download the dataset (see README.md) into ./data/
so that ./data/Training/<class>/*.jpg and ./data/Testing/<class>/*.jpg exist.
"""

import argparse
import random
import numpy as np
import torch

import cv2

from config import RANDOM_SEED, TRAIN_DIR
from src.dataset import list_image_paths
from src.texture_features import batch_extract_features, plot_feature_distributions
from src.preprocessing import visualize_preprocessing_steps
from src.ablation import run_ablation_study


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_glcm_analysis(sample_per_class: int = 150):
    """
    Run GLCM texture analysis on a sample of training images per class.
    Sampling (rather than the full dataset) keeps this exploratory step fast;
    it's meant as supporting analysis, not the main result.
    """
    print("\n=== GLCM Texture Feature Analysis ===")
    filepaths, labels = list_image_paths(TRAIN_DIR)

    # Save a one-figure visualization of the preprocessing pipeline
    # (Original -> CLAHE -> Median Filter -> Final) using the first
    # available training image as the example.
    if filepaths:
        sample_image = cv2.imread(filepaths[0], cv2.IMREAD_COLOR)
        if sample_image is not None:
            visualize_preprocessing_steps(sample_image)

    from config import CLASS_NAMES
    sampled_paths, sampled_labels = [], []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_paths = [fp for fp, lb in zip(filepaths, labels) if lb == class_idx]
        chosen = class_paths[:sample_per_class]
        sampled_paths.extend(chosen)
        sampled_labels.extend([class_name] * len(chosen))

    df = batch_extract_features(sampled_paths, sampled_labels)
    plot_feature_distributions(df)

    from config import LOGS_DIR
    import os
    csv_path = os.path.join(LOGS_DIR, "glcm_features.csv")
    os.makedirs(LOGS_DIR, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved raw GLCM features -> {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-glcm", action="store_true", help="Skip GLCM texture analysis step")
    parser.add_argument("--glcm-only", action="store_true", help="Only run GLCM analysis, skip training")
    args = parser.parse_args()

    set_seed()

    if args.glcm_only:
        run_glcm_analysis()
    elif args.skip_glcm:
        run_ablation_study()
    else:
        run_glcm_analysis()
        run_ablation_study()

    print("\nPipeline complete. See results/ for plots, models/, and logs/.")
