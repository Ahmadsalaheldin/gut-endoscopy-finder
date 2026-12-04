# PyTorch Dataset for Part A (classification).
# Reads the one shared split table, so every image stays in its assigned split.
# Research project only, not a diagnostic tool.

from pathlib import Path                        # built-in: file and folder paths
import numpy as np                              # arrays of numbers
import pandas as pd                             # tables
import torch                                    # deep learning
from PIL import Image                           # open images
from torchvision import transforms              # resize, augment, normalise

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above src/)
RESULTS = ROOT / "results"                      # splits.csv and clean_images.csv are read from here
SIZE = 224                                      # every image becomes 224 x 224 pixels
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet colour statistics: what pretrained models expect


def load_table(dataset):
    """Classification images of one dataset, with their split, class and file path."""
    splits = pd.read_csv(RESULTS / "splits.csv", dtype=str)
    paths = pd.read_csv(RESULTS / "clean_images.csv", dtype=str)[["id", "part", "path"]]
    table = splits.merge(paths, on=["id", "part"])            # add the file path to each row
    return table[(table["dataset"] == dataset) & (table["part"] == "classification")]


def make_transform(train):
    """Resize and normalise every image; add light random changes (augmentation) for training only."""
    steps = [transforms.Resize((SIZE, SIZE))]
    if train:
        steps += [transforms.RandomHorizontalFlip(),          # mirror left-right
                  transforms.RandomVerticalFlip(),            # mirror up-down
                  transforms.RandomRotation(10),              # rotate up to 10 degrees
                  transforms.ColorJitter(0.1, 0.1, 0.1)]      # small brightness, contrast, saturation changes
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class EndoscopyDataset(torch.utils.data.Dataset):
    """Images of one dataset and one split. Gives (image tensor, class number) pairs."""

    def __init__(self, dataset, split, classes=None):
        table = load_table(dataset)
        # class names in a fixed order (alphabetical, from the training set) unless given
        self.classes = classes or sorted(table.loc[table["split"] == "train", "class"].unique())
        self.rows = table[table["split"] == split].reset_index(drop=True)
        self.labels = [self.classes.index(c) for c in self.rows["class"]]   # class name -> number
        self.transform = make_transform(train=(split == "train"))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image = Image.open(ROOT / self.rows.loc[i, "path"]).convert("RGB")
        return self.transform(image), self.labels[i]


def class_weights(train_set):
    """Weight per class = total / (number of classes x class count): rare classes count more in the loss."""
    counts = np.bincount(train_set.labels, minlength=len(train_set.classes))
    return torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
