# Part A models, built in one place so training, evaluation and Grad-CAM use the same model.
# efficientnet = EfficientNet-B0 fine-tuned, resnet50 = ResNet50 fine-tuned (both pretrained on ImageNet),
# smallcnn = a small CNN trained from scratch. (The CNN-SVM is in cnn_svm.py.)
# Research project only, not a diagnostic tool.

from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights, resnet50, ResNet50_Weights

CNN_MODELS = ["efficientnet", "smallcnn", "resnet50"]


def build_efficientnet(n_classes, dropout=0.2, pretrained=True):
    """EfficientNet-B0 with ImageNet weights; its last layer is replaced to predict our classes."""
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features             # 1280 numbers come out of the network body
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, n_classes))
    return model


def build_resnet50(n_classes, dropout=0.2, pretrained=True):
    """ResNet50 with ImageNet weights; its last layer is replaced to predict our classes."""
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, n_classes))   # 2048 -> classes
    return model


class SmallCNN(nn.Module):
    """A small CNN from scratch: 4 blocks of (3x3 convolution, batch norm, ReLU, 2x2 max-pool),
    then the average of each feature map, dropout and one linear layer. 224 x 224 in -> 14 x 14 maps."""

    def __init__(self, n_classes, dropout=0.2):
        super().__init__()
        blocks = []
        for c_in, c_out in [(3, 32), (32, 64), (64, 128), (128, 256)]:
            blocks.append(nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                                        nn.ReLU(), nn.MaxPool2d(2)))
        self.features = nn.Sequential(*blocks)                 # the same name as in EfficientNet (for Grad-CAM)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_classifier(model, n_classes, dropout=0.2, pretrained=True):
    """One of CNN_MODELS by name. (pretrained is ignored for smallcnn: it always starts from random weights.)"""
    if model == "efficientnet":
        return build_efficientnet(n_classes, dropout, pretrained)
    if model == "resnet50":
        return build_resnet50(n_classes, dropout, pretrained)
    if model == "smallcnn":
        return SmallCNN(n_classes, dropout)
    raise ValueError(f"Unknown model {model}")


def cam_layer(model):
    """The last convolution block, whose feature maps Grad-CAM uses."""
    return model.layer4 if hasattr(model, "layer4") else model.features[-1]   # ResNet50 / EfficientNet, SmallCNN


def count_parameters(model):
    """Total parameters, and how many of them are trained."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
