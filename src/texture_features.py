"""
texture_features.py
--------------------
Gray-Level Co-occurrence Matrix (GLCM) texture analysis.

This is the project's "classical signal & image processing" component,
separate from the deep learning pipeline. It answers the advertisement's
"signal & image processing" line without requiring frequency-domain
methods (STFT/wavelets) that are harder to defend under follow-up
questioning.

What GLCM measures, in one sentence each:
- Contrast:     how much local intensity variation exists (rough vs smooth)
- Energy (ASM): texture uniformity -- higher means more orderly/repetitive
- Homogeneity:  closeness of the distribution of elements to the GLCM diagonal
- Correlation:  how correlated a pixel is to its neighbor across the image
- Dissimilarity: similar to contrast, weighted linearly instead of quadratically

We compute these per image and compare distributions across the four tumor
classes. This is exploratory, not part of the CNN training pipeline --
it exists to show classical image-analysis reasoning alongside deep learning.
"""

import os
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from config import CLASS_NAMES, PLOTS_DIR

GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPERTIES = ["contrast", "energy", "homogeneity", "correlation", "dissimilarity"]
GLCM_LEVELS = 256


def extract_glcm_features(gray_image: np.ndarray) -> dict:
    """
    Compute GLCM texture features for a single grayscale image.
    Angles are averaged to make the descriptor rotation-invariant.
    """
    if gray_image.dtype != np.uint8:
        gray_image = gray_image.astype(np.uint8)

    glcm = graycomatrix(
        gray_image,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    features = {}
    for prop in GLCM_PROPERTIES:
        values = graycoprops(glcm, prop)  # shape (n_distances, n_angles)
        features[prop] = float(np.mean(values))
    return features


def batch_extract_features(filepaths: list, labels: list) -> pd.DataFrame:
    """
    Extract GLCM features for a list of image paths and return a DataFrame
    with one row per image: features + class label.
    """
    rows = []
    for path, label in zip(filepaths, labels):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        feats = extract_glcm_features(img)
        feats["label"] = label
        feats["filepath"] = path
        rows.append(feats)
    return pd.DataFrame(rows)


def plot_feature_distributions(df: pd.DataFrame, save_dir: str = PLOTS_DIR):
    """Boxplots of each GLCM feature grouped by tumor class -- exploratory analysis output."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for i, prop in enumerate(GLCM_PROPERTIES):
        sns.boxplot(data=df, x="label", y=prop, ax=axes[i], order=CLASS_NAMES)
        axes[i].set_title(f"GLCM {prop.capitalize()} by Tumor Class")
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=30)

    # hide unused subplot
    for j in range(len(GLCM_PROPERTIES), len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    out_path = os.path.join(save_dir, "glcm_feature_distributions.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved GLCM feature distribution plot -> {out_path}")


if __name__ == "__main__":
    # Synthetic sanity check
    rng = np.random.default_rng(0)
    synthetic = (rng.normal(128, 40, (128, 128)).clip(0, 255)).astype(np.uint8)
    feats = extract_glcm_features(synthetic)
    print("GLCM features on synthetic image:", feats)
