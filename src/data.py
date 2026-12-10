# PyTorch Dataset for Part A (classification).
# Reads the one shared split table, so every image stays in its assigned split.
# Research project only, not a diagnostic tool.

import os                                       # built-in: which operating system
from pathlib import Path                        # built-in: file and folder paths
import numpy as np                              # arrays of numbers
import pandas as pd                             # tables
import torch                                    # deep learning
from PIL import Image, ImageDraw                # open images, draw on them
from torchvision import transforms              # resize, augment, normalise

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above src/)
RESULTS = ROOT / "results"                      # splits.csv and clean_images.csv are read from here
SIZE = 224                                      # every image becomes 224 x 224 pixels
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet colour statistics: what pretrained models expect
# DataLoader helper processes: 2 on Colab (Linux). Windows cannot start them from our scripts, so 0 there.
WORKERS = 0 if os.name == "nt" else 2

# HyperKvasir overlay rectangles, painted black only when mask_overlay=True (the overlay-mask experiment).
# Each rectangle is (left, top, right, bottom) as shares of width and height (0-1), not pixels,
# because HyperKvasir images have different sizes.
# Values read from results/overlay_samples_grid.png (12 training images with a 10% grid).
OVERLAY_BOX = [
    (0.00, 0.66, 0.35, 1.00),                   # green camera-position box (bottom left)
    (0.00, 0.08, 0.27, 0.70),                   # patient-info text block (left side)
    (0.92, 0.75, 1.00, 0.90),                   # small magnet icon (right side)
]


def open_image(path, mask_overlay=False):
    """Open an image as RGB. With mask_overlay, paint every overlay rectangle black (before any resizing)."""
    image = Image.open(ROOT / path).convert("RGB")
    if mask_overlay:
        if not OVERLAY_BOX:
            raise ValueError("OVERLAY_BOX is not set yet in src/data.py")
        w, h = image.size
        draw = ImageDraw.Draw(image)
        for left, top, right, bottom in OVERLAY_BOX:
            draw.rectangle([left * w, top * h, right * w, bottom * h], fill="black")
    return image


def load_table(dataset):
    """Classification images of one dataset, with their split, class and file path."""
    splits = pd.read_csv(RESULTS / "splits.csv", dtype=str)
    paths = pd.read_csv(RESULTS / "clean_images.csv", dtype=str)[["id", "part", "path"]]
    table = splits.merge(paths, on=["id", "part"])            # add the file path to each row
    return table[(table["dataset"] == dataset) & (table["part"] == "classification")]


def make_transform(train, aug="light"):
    """Resize and normalise every image. Training images also get random changes (augmentation):
    none = no changes; light = flips, small rotation, small colour changes (the original setting);
    strong = random crop-and-zoom, flips, bigger rotation, stronger colour changes, light blur;
    colour = flips plus brightness, contrast, saturation and hue changes only (no rotation, no crop)."""
    steps = [transforms.Resize((SIZE, SIZE))]
    if train and aug == "light":
        steps += [transforms.RandomHorizontalFlip(),          # mirror left-right
                  transforms.RandomVerticalFlip(),            # mirror up-down
                  transforms.RandomRotation(10),              # rotate up to 10 degrees
                  transforms.ColorJitter(0.1, 0.1, 0.1)]      # small brightness, contrast, saturation changes
    elif train and aug == "strong":
        steps = [transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),   # keep 70-100% of the image, resize to 224
                 transforms.RandomHorizontalFlip(),
                 transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(20),               # rotate up to 20 degrees
                 transforms.ColorJitter(0.2, 0.2, 0.2, 0.02), # stronger colour changes; hue only a little (colour matters)
                 transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.3)]   # light blur, 30% of images
    elif train and aug == "colour":
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.RandomVerticalFlip(),
                  transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)]   # brightness, contrast, saturation, small hue shift
    elif train and aug != "none":
        raise ValueError(f"Unknown augmentation: {aug} (use none, light, strong or colour)")
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class EndoscopyDataset(torch.utils.data.Dataset):
    """Images of one dataset and one split. Gives (image tensor, class number) pairs."""

    def __init__(self, dataset, split, classes=None, mask_overlay=False, aug="light"):
        if mask_overlay and dataset != "hyperkvasir":
            raise ValueError("mask_overlay is only for HyperKvasir (Kvasir-Capsule has no overlay box)")
        self.mask_overlay = mask_overlay                          # same masking for train, val and test
        table = load_table(dataset)
        # class names in a fixed order (alphabetical, from the training set) unless given
        self.classes = classes or sorted(table.loc[table["split"] == "train", "class"].unique())
        self.rows = table[table["split"] == split].reset_index(drop=True)
        self.labels = [self.classes.index(c) for c in self.rows["class"]]   # class name -> number
        self.transform = make_transform(train=(split == "train"), aug=aug)   # val and test: never augmented

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image = open_image(self.rows.loc[i, "path"], self.mask_overlay)
        return self.transform(image), self.labels[i]


def suffix(mask_overlay):
    """File-name ending for masked runs, so unmasked results are never overwritten."""
    return "_masked" if mask_overlay else ""


def class_weights(train_set):
    """Weight per class = total / (number of classes x class count): rare classes count more in the loss."""
    counts = np.bincount(train_set.labels, minlength=len(train_set.classes))
    return torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)


def video_of(path):
    """Kvasir-Capsule video ID: the file-name part before the first '_' (e.g. 131368cc17e44240_28955.jpg)."""
    return Path(path).name.split("_")[0]


class FramesPerVideoSampler(torch.utils.data.Sampler):
    """Each epoch, picks at most max_per_video random frames from every training video, then shuffles them.
    Long videos (many near-identical frames) then count less; every epoch sees a new random choice."""

    def __init__(self, dataset, max_per_video, seed=42):
        videos = dataset.rows["path"].map(video_of)
        self.groups = [list(index) for index in videos.groupby(videos).groups.values()]   # positions per video
        self.max_per_video, self.seed, self.epoch = max_per_video, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch                                     # a different (but repeatable) choice per epoch

    def __len__(self):
        return sum(min(len(group), self.max_per_video) for group in self.groups)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        chosen = []
        for group in self.groups:
            order = torch.randperm(len(group), generator=generator)[:self.max_per_video]
            chosen += [group[i] for i in order]
        return iter([chosen[i] for i in torch.randperm(len(chosen), generator=generator)])
