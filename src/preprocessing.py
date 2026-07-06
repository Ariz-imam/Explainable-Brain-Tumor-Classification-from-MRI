"""
preprocessing.py
-----------------
Classical image-processing pipeline applied before the image reaches the
neural network.

Two techniques, each with a one-sentence interview answer:

1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
   MRI slices often have poor LOCAL contrast (a tumor region can blend into
   surrounding tissue). Global histogram equalization over-amplifies noise
   in flat regions. CLAHE equalizes contrast in small tiles independently
   and clips the histogram to limit noise amplification.

2. Median filter
   MRI images contain salt-and-pepper style noise from acquisition.
   A median filter removes this noise while preserving edges (unlike a
   mean/Gaussian blur, which would smear tumor boundaries).

Both operations run on the grayscale intensity before the image is resized
and converted back to 3 channels for the pretrained CNN.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from config import (
    CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE, MEDIAN_KERNEL_SIZE, IMAGE_SIZE,
    PLOTS_DIR,
)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Ensure a single-channel image regardless of input format."""
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return image


def apply_clahe(gray_image: np.ndarray) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    return clahe.apply(gray_image)


def apply_median_filter(gray_image: np.ndarray, ksize: int = MEDIAN_KERNEL_SIZE) -> np.ndarray:
    """Apply median filtering to remove salt-and-pepper noise while preserving edges."""
    return cv2.medianBlur(gray_image, ksize)


def normalize_image(gray_image: np.ndarray) -> np.ndarray:
    """Scale pixel intensities to [0, 255] uint8 range (min-max normalization)."""
    img = gray_image.astype(np.float32)
    min_val, max_val = img.min(), img.max()
    if max_val - min_val < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    normed = (img - min_val) / (max_val - min_val) * 255.0
    return normed.astype(np.uint8)


def resize_image(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def gray_to_3channel(gray_image: np.ndarray) -> np.ndarray:
    """Stack grayscale into 3 channels so it can feed a pretrained RGB CNN backbone."""
    return cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)


def preprocess_pipeline(image: np.ndarray, mode: str = "preprocessed") -> np.ndarray:
    """
    Full preprocessing pipeline used consistently by BOTH the ablation arms,
    so the only difference between 'raw' and 'preprocessed' is CLAHE + median
    filtering -- everything else (resize, normalization, channel format) is
    identical. This isolates exactly what the ablation study is measuring.

    Parameters
    ----------
    image : np.ndarray
        Input image, any of grayscale / BGR / RGB.
    mode : str
        'raw'          -> only resize + normalize (baseline arm)
        'preprocessed' -> CLAHE + median filter + resize + normalize (treatment arm)

    Returns
    -------
    np.ndarray, shape (IMAGE_SIZE, IMAGE_SIZE, 3), dtype uint8
    """
    gray = to_grayscale(image)

    if mode == "preprocessed":
        gray = apply_clahe(gray)
        gray = apply_median_filter(gray)

    gray = normalize_image(gray)
    gray = resize_image(gray)
    rgb = gray_to_3channel(gray)
    return rgb


def visualize_preprocessing_steps(image: np.ndarray, save_dir: str = PLOTS_DIR,
                                   filename: str = "preprocessing_steps.png"):
    """
    Save a single figure showing: Original -> CLAHE -> Median Filter -> Final
    (normalized + resized). This is the one figure that makes the
    preprocessing pipeline immediately legible to a reviewer, rather than
    something they have to take on faith from the code.
    """
    os.makedirs(save_dir, exist_ok=True)

    gray = to_grayscale(image)
    after_clahe = apply_clahe(gray)
    after_median = apply_median_filter(after_clahe)
    final = resize_image(normalize_image(after_median))

    steps = [
        ("Original (grayscale)", gray),
        ("After CLAHE", after_clahe),
        ("After Median Filter", after_median),
        ("Final (normalized + resized)", final),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, (title, img) in zip(axes, steps):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.tight_layout()
    out_path = os.path.join(save_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved preprocessing pipeline visualization -> {out_path}")
    return out_path


if __name__ == "__main__":
    # Quick sanity check on a synthetic noisy image
    rng = np.random.default_rng(0)
    synthetic = (rng.normal(128, 40, (256, 256)).clip(0, 255)).astype(np.uint8)
    # inject salt-and-pepper noise
    mask = rng.random((256, 256)) < 0.02
    synthetic[mask] = rng.choice([0, 255], size=mask.sum())

    raw_out = preprocess_pipeline(synthetic, mode="raw")
    prep_out = preprocess_pipeline(synthetic, mode="preprocessed")
    print("raw output shape:", raw_out.shape, raw_out.dtype)
    print("preprocessed output shape:", prep_out.shape, prep_out.dtype)
    print("Sanity check passed.")
