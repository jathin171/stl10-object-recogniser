"""Rebuild the trained architecture. No pretrained weights are downloaded: the app runs offline."""
import torch.nn as nn
from torchvision import models


class Classifier(nn.Module):
    """ResNet-18 encoder (512-d features) + linear head. Same layout as the training notebook, Section 7."""

    def __init__(self, n_classes):
        super().__init__()
        self.encoder = models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.head = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.head(self.encoder(x))


def build_model(state_dict, n_classes):
    """Choose the layout from the saved weights, then load them strictly (any mismatch is an error)."""
    if any(k.startswith("encoder.") for k in state_dict):          # final notebook export
        model = Classifier(n_classes)
    elif "fc.weight" in state_dict:                                  # Milestone 2 export (torchvision ResNet-18)
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    else:
        raise ValueError("Unrecognised weights file: expected a ResNet-18 state_dict")
    head = state_dict.get("head.weight", state_dict.get("fc.weight"))
    if head.shape[0] != n_classes:
        raise ValueError(f"Weights have {head.shape[0]} outputs but classes.json lists {n_classes} classes")
    model.load_state_dict(state_dict, strict=True)
    return model.eval()
