"""
model.py
--------
EfficientNet-B0 with a replaced classification head, used via transfer
learning.

Why EfficientNet-B0 (your one-sentence interview answer):
Pretrained on ImageNet, far fewer parameters than ResNet50/VGG variants
of similar accuracy, which matters on a medical dataset of only a few
thousand images where a huge network would overfit. Its compound scaling
(depth/width/resolution together) gives strong accuracy per parameter,
and torchvision ships pretrained weights out of the box.

Why transfer learning at all:
Training a CNN from scratch on ~5,000 medical images would badly overfit.
ImageNet pretraining gives the network general low-level visual features
(edges, textures, shapes) that transfer well to grayscale-derived medical
images, so we only need to adapt the final layers to our 4 classes.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from config import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES, freeze_backbone: bool = True) -> nn.Module:
    """
    Load ImageNet-pretrained EfficientNet-B0 and replace its classifier head.

    Parameters
    ----------
    num_classes : int
    freeze_backbone : bool
        If True, freeze all convolutional feature-extraction layers and only
        train the new classifier head -- fast, resists overfitting on a small
        dataset. Set False to fine-tune the whole network for a few epochs
        once the head has converged (standard 2-stage transfer learning).
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    return model


def unfreeze_backbone(model: nn.Module) -> nn.Module:
    """Unfreeze all layers for stage-2 fine-tuning at a lower learning rate."""
    for param in model.parameters():
        param.requires_grad = True
    return model


def get_target_layer_for_gradcam(model: nn.Module):
    """
    Return the last convolutional layer of EfficientNet-B0's feature extractor.
    Grad-CAM needs gradients at the last conv layer, since that's the last
    point where spatial location information still exists before pooling.
    """
    return model.features[-1]


if __name__ == "__main__":
    m = build_model()
    dummy = torch.randn(2, 3, 224, 224)
    out = m(dummy)
    print("Output shape:", out.shape)  # expected: (2, 4)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    print(f"Trainable params: {trainable:,} / {total:,}")
