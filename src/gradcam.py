"""
gradcam.py
----------
Grad-CAM (Gradient-weighted Class Activation Mapping).

One-sentence interview answer:
Grad-CAM computes the gradient of the predicted class score with respect
to the feature maps of the last convolutional layer, uses the average of
those gradients as importance weights for each channel, and produces a
heatmap showing which image regions most influenced the prediction --
turning a black-box CNN output into something a clinician can visually
sanity-check against the actual tumor location.

Why the LAST conv layer specifically: it's the deepest point in the network
that still retains spatial (location) information before global pooling
collapses it into a flat feature vector.
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import DEVICE, CLASS_NAMES, GRADCAM_DIR
from src.model import build_model, get_target_layer_for_gradcam

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        input_tensor: shape (1, 3, H, W), already normalized
        Returns a (H, W) heatmap in range [0, 1].
        """
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        gradients = self.gradients[0]      # (C, h, w)
        activations = self.activations[0]  # (C, h, w)

        weights = gradients.mean(dim=(1, 2))  # (C,) -- global average pool of gradients
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)  # only positive influence, per the original Grad-CAM paper
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam = cam.cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        return cam, class_idx


def denormalize_to_uint8(tensor_img: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization for visualization purposes."""
    img = tensor_img.cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def overlay_heatmap(original_rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (heatmap * alpha + original_rgb_uint8 * (1 - alpha)).astype(np.uint8)
    return overlay


def save_gradcam_examples(model_path: str, test_loader, mode_name: str, num_examples: int = 8):
    """Save a grid of Grad-CAM overlays for a handful of test images."""
    os.makedirs(GRADCAM_DIR, exist_ok=True)

    model = build_model(freeze_backbone=True).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    target_layer = get_target_layer_for_gradcam(model)
    cam_generator = GradCAM(model, target_layer)

    saved = 0
    for images, labels in test_loader:
        for i in range(images.size(0)):
            if saved >= num_examples:
                break

            input_tensor = images[i:i+1].to(DEVICE)
            true_label = labels[i].item()

            cam, pred_class = cam_generator.generate(input_tensor)
            original = denormalize_to_uint8(images[i])
            overlay = overlay_heatmap(original, cam)

            fname = f"gradcam_{mode_name}_{saved:02d}_true-{CLASS_NAMES[true_label]}_pred-{CLASS_NAMES[pred_class]}.png"
            out_path = os.path.join(GRADCAM_DIR, fname)
            cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            saved += 1

        if saved >= num_examples:
            break

    print(f"Saved {saved} Grad-CAM examples -> {GRADCAM_DIR}")


if __name__ == "__main__":
    from src.dataset import get_dataloaders
    from config import MODELS_DIR

    mode = "preprocessed"
    _, _, test_loader, _ = get_dataloaders(mode=mode)
    model_path = os.path.join(MODELS_DIR, f"best_model_{mode}.pt")
    save_gradcam_examples(model_path, test_loader, mode_name=mode)
