# Part A models, built in one place so training, evaluation and Grad-CAM use the same model.
# Research project only, not a diagnostic tool.

from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_efficientnet(n_classes, dropout=0.2, pretrained=True):
    """EfficientNet-B0 with ImageNet weights; its last layer is replaced to predict our classes."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features             # 1280 numbers come out of the network body
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, n_classes))
    return model


def count_parameters(model):
    """Total parameters, and how many of them are trained."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
