# Part B models: a small U-Net written from scratch, and U-Nets with a pretrained ResNet34 or ResNet50 encoder.
# Both output one number per pixel (a logit): above 0 means "polyp".
# Research project only, not a diagnostic tool.

import torch
from torch import nn
import segmentation_models_pytorch as smp       # ready-made segmentation models with pretrained encoders


def conv_block(c_in, c_out):
    """Two 3x3 convolutions, each followed by batch norm and ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    """U-Net: the encoder shrinks the image 4 times, the decoder grows it back,
    and skip connections pass fine detail from each encoder level to the decoder."""

    def __init__(self, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]     # channels per level: 32 ... 512
        self.down = nn.ModuleList([conv_block(3, c[0])] + [conv_block(c[k], c[k + 1]) for k in range(4)])
        self.pool = nn.MaxPool2d(2)                              # halves height and width
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[k + 1], c[k], 2, stride=2) for k in reversed(range(4))])
        self.dec = nn.ModuleList([conv_block(c[k] * 2, c[k]) for k in reversed(range(4))])
        self.out = nn.Conv2d(c[0], 1, 1)                         # 1 output channel: polyp logit

    def forward(self, x):
        skips = []
        for k, block in enumerate(self.down):                    # encoder
            x = block(x if k == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()                                          # the deepest level
        for up, dec in zip(self.up, self.dec):                   # decoder
            x = dec(torch.cat([up(x), skips.pop()], dim=1))      # grow, then join the skip connection
        return self.out(x)


def build_seg_model(name, pretrained=True):
    """'unet' = from scratch; 'unet_resnet34' / 'unet_resnet50' = U-Net with a ResNet34 / ResNet50 encoder
    pretrained on ImageNet."""
    if name == "unet":
        return SmallUNet()
    if name in ["unet_resnet34", "unet_resnet50"]:
        encoder = name.removeprefix("unet_")                    # resnet34 or resnet50
        return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=1)
    raise ValueError(f"Unknown model {name}")


def dice_loss(logits, masks, eps=1.0):
    """Soft Dice loss per image (1 - overlap score), averaged over the batch."""
    probs = torch.sigmoid(logits)
    overlap = (probs * masks).sum(dim=(1, 2, 3))
    total = probs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    return (1 - (2 * overlap + eps) / (total + eps)).mean()


def make_loss(name):
    """'bce', 'dice' or 'bce+dice' (the sum of both)."""
    bce = nn.BCEWithLogitsLoss()
    if name == "bce":
        return bce
    if name == "dice":
        return dice_loss
    return lambda logits, masks: bce(logits, masks) + dice_loss(logits, masks)


def seg_metrics(logits, masks, eps=1e-7):
    """Per-image Dice, IoU, precision, recall of the 0/1 prediction (pixel is polyp if probability > 0.5).
    eps avoids dividing by zero. An image with no polyp where the model also predicts nothing is a
    correct answer: all four scores are 1 there."""
    pred = (logits > 0).float()                                  # logit > 0 is the same as probability > 0.5
    tp = (pred * masks).sum(dim=(1, 2, 3))                       # polyp pixels found
    fp = (pred * (1 - masks)).sum(dim=(1, 2, 3))                 # background marked as polyp
    fn = ((1 - pred) * masks).sum(dim=(1, 2, 3))                 # polyp pixels missed
    perfect = (tp + fp + fn) == 0                                # no polyp, nothing predicted
    return {"dice": ((2 * tp + eps) / (2 * tp + fp + fn + eps)).tolist(),
            "iou": ((tp + eps) / (tp + fp + fn + eps)).tolist(),
            "precision": torch.where(perfect, 1.0, tp / (tp + fp + eps)).tolist(),
            "recall": torch.where(perfect, 1.0, tp / (tp + fn + eps)).tolist()}
