"""
dataset.py
----------
PyTorch Dataset that reads MRI images from the Kaggle folder structure and
applies either the 'raw' or 'preprocessed' pipeline, depending on which
ablation arm is being trained.

Expected folder layout (from the Kaggle "Brain Tumor MRI Dataset"):

    data/Training/glioma/*.jpg
    data/Training/meningioma/*.jpg
    data/Training/notumor/*.jpg
    data/Training/pituitary/*.jpg
    data/Testing/<same 4 classes>/*.jpg
"""

import os
import glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T

from config import (
    CLASS_NAMES, TRAIN_DIR, TEST_DIR, BATCH_SIZE, VAL_SPLIT,
    RANDOM_SEED, IMAGE_SIZE,
)
from src.preprocessing import preprocess_pipeline

# ImageNet normalization stats -- required since we use an ImageNet-pretrained backbone
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def list_image_paths(root_dir: str):
    """Return (filepaths, integer_labels) for all images under root_dir/<class_name>/*."""
    filepaths, labels = [], []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(root_dir, class_name)
        pattern = os.path.join(class_dir, "*")
        for fp in glob.glob(pattern):
            if fp.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(fp)
                labels.append(class_idx)
    return filepaths, labels


class BrainMRIDataset(Dataset):
    """
    mode: 'raw' or 'preprocessed' -- controls whether CLAHE + median filtering
    is applied. This is the single toggle used by the ablation study.
    """

    def __init__(self, filepaths, labels, mode="preprocessed", augment=False):
        self.filepaths = filepaths
        self.labels = labels
        self.mode = mode

        aug_transforms = []
        if augment:
            aug_transforms = [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=10),
            ]

        self.transform = T.Compose(
            aug_transforms
            + [
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        path = self.filepaths[idx]
        label = self.labels[idx]

        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")

        processed = preprocess_pipeline(image, mode=self.mode)  # HWC, uint8, RGB
        tensor = self.transform(processed)  # applies ToTensor + Normalize (+ augment)

        return tensor, label


def get_dataloaders(mode: str = "preprocessed", batch_size: int = BATCH_SIZE):
    """
    Build train / val / test DataLoaders for a given ablation mode.

    Returns
    -------
    train_loader, val_loader, test_loader, class_names
    """
    train_paths, train_labels = list_image_paths(TRAIN_DIR)
    test_paths, test_labels = list_image_paths(TEST_DIR)

    if len(train_paths) == 0:
        raise RuntimeError(
            f"No training images found under {TRAIN_DIR}. "
            "Download the dataset and place it under data/Training and data/Testing "
            "(see README.md for the exact Kaggle dataset and folder layout)."
        )

    full_train_dataset = BrainMRIDataset(train_paths, train_labels, mode=mode, augment=True)
    test_dataset = BrainMRIDataset(test_paths, test_labels, mode=mode, augment=False)

    val_size = int(len(full_train_dataset) * VAL_SPLIT)
    train_size = len(full_train_dataset) - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_subset, val_subset = random_split(
        full_train_dataset, [train_size, val_size], generator=generator
    )

    # validation set should NOT use train-time augmentation; rebuild it without augment
    val_subset.dataset = BrainMRIDataset(train_paths, train_labels, mode=mode, augment=False)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, CLASS_NAMES


if __name__ == "__main__":
    # Sanity check without needing the real dataset present
    print("CLASS_NAMES:", CLASS_NAMES)
    print("This module builds dataloaders once data/Training and data/Testing exist.")
