# Part A models, built in one place so training, evaluation and Grad-CAM use the same model.
# efficientnet = EfficientNet-B0 fine-tuned, resnet50 = ResNet50 fine-tuned (both pretrained on ImageNet),
# smallcnn = a small CNN trained from scratch. convnext_linear / dinov2_linear = a frozen pretrained network
# (ConvNeXt-Tiny / DINOv2-small) with only one new linear layer trained on top. (The CNN-SVM is in cnn_svm.py.)
# Research project only, not a diagnostic tool.

from torch import nn
from torchvision.models import (convnext_tiny, ConvNeXt_Tiny_Weights, efficientnet_b0, EfficientNet_B0_Weights,
                                resnet50, ResNet50_Weights)

CNN_MODELS = ["efficientnet", "smallcnn", "resnet50", "convnext_linear", "dinov2_linear"]   # all trained by train_cnn.py
GRADCAM_MODELS = ["efficientnet", "smallcnn", "resnet50", "convnext_linear"]   # DINOv2 has no feature maps
DINOV2 = "vit_small_patch14_dinov2.lvd142m"     # DINOv2-small in the timm library (weights from Hugging Face)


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


class LinearProbe(nn.Module):
    """A frozen pretrained network (backbone) + one trainable linear layer (head). Only the head learns."""

    def __init__(self, backbone, n_features, n_classes, dropout):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False                            # frozen: these weights never change
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, n_classes))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()                                   # the frozen part always works as in testing
        return self

    def forward(self, x):
        return self.head(self.backbone(x))


def build_convnext_linear(n_classes, dropout=0.2, pretrained=True):
    """ConvNeXt-Tiny (ImageNet weights) without its last layer: 768 features per image."""
    backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    backbone.classifier[2] = nn.Identity()                     # keep the norm and flatten, drop the 1000-class layer
    return LinearProbe(backbone, 768, n_classes, dropout)


def build_dinov2_linear(n_classes, dropout=0.2, pretrained=True):
    """DINOv2-small (self-supervised vision transformer) via timm: 384 features per image, 224 x 224 input.
    Raises an error if the weights cannot be downloaded (train_cnn.py turns that into a clear message)."""
    import timm                                                # comes with segmentation_models_pytorch
    backbone = timm.create_model(DINOV2, pretrained=pretrained, num_classes=0, img_size=224)
    return LinearProbe(backbone, backbone.num_features, n_classes, dropout)


def build_classifier(model, n_classes, dropout=0.2, pretrained=True):
    """One of CNN_MODELS by name. (pretrained is ignored for smallcnn: it always starts from random weights.)"""
    if model == "efficientnet":
        return build_efficientnet(n_classes, dropout, pretrained)
    if model == "resnet50":
        return build_resnet50(n_classes, dropout, pretrained)
    if model == "smallcnn":
        return SmallCNN(n_classes, dropout)
    if model == "convnext_linear":
        return build_convnext_linear(n_classes, dropout, pretrained)
    if model == "dinov2_linear":
        return build_dinov2_linear(n_classes, dropout, pretrained)
    raise ValueError(f"Unknown model {model}")


def cam_layer(model):
    """The last convolution block, whose feature maps Grad-CAM uses."""
    if isinstance(model, LinearProbe):
        return model.backbone.features[-1]                     # ConvNeXt (DINOv2 has no feature maps)
    return model.layer4 if hasattr(model, "layer4") else model.features[-1]   # ResNet50 / EfficientNet, SmallCNN


def count_parameters(model):
    """Total parameters, and how many of them are trained."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
