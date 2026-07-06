"""
config.py
---------
Single source of truth for paths and hyperparameters.
Keeping everything here means you can explain your design choices
by pointing at one file, and change an experiment by editing one place.
"""

import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Expected structure after you download the Kaggle dataset:
#   data/Training/glioma/*.jpg
#   data/Training/meningioma/*.jpg
#   data/Training/notumor/*.jpg
#   data/Training/pituitary/*.jpg
#   data/Testing/glioma/*.jpg  ... (same 4 classes)
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR = os.path.join(DATA_DIR, "Testing")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")
GRADCAM_DIR = os.path.join(RESULTS_DIR, "gradcam_examples")

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Image settings
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224          # EfficientNet-B0 default input resolution
CHANNELS = 3

# CLAHE params
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)

# Median filter kernel size (must be odd)
MEDIAN_KERNEL_SIZE = 3

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
VAL_SPLIT = 0.15           # fraction of Training/ held out for validation
RANDOM_SEED = 42
EARLY_STOPPING_PATIENCE = 4

# Whether to freeze the EfficientNet-B0 convolutional backbone and train only
# the new classifier head. True is the safer default on a dataset this size
# (see README section 5, "Why freeze the backbone initially?"). Set False to
# fine-tune the whole network if you have more data/epochs to spare.
FREEZE_BACKBONE = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Ablation study settings
# ---------------------------------------------------------------------------
# We train the SAME architecture twice, changing only the preprocessing,
# to isolate the effect of CLAHE + median filtering. This is the project's
# core "research contribution" beyond a plain Kaggle classifier.
ABLATION_MODES = ["raw", "preprocessed"]
