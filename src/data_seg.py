# PyTorch Dataset for Part B (polyp segmentation): gives (image, mask) pairs.
# Reads the one shared split table (part = segmentation), so every image stays in its assigned split.
# HyperKvasir: train / val / test. KvasirCapsule-SEG: "test-only" (external test, never trained on).
# Research project only, not a diagnostic tool.

import pandas as pd
import torch
from PIL import Image
from torchvision import tv_tensors              # marks a tensor as "image" or "mask" for the transforms
from torchvision.transforms import v2           # transforms that move image and mask together
from data import ROOT, RESULTS, MEAN, STD

SIZE = 256                                      # every image and mask becomes 256 x 256 pixels


def load_seg_table(dataset, split):
    """Segmentation images of one dataset and split, with their file paths."""
    splits = pd.read_csv(RESULTS / "splits.csv", dtype=str)
    paths = pd.read_csv(RESULTS / "clean_images.csv", dtype=str)[["id", "part", "path"]]
    table = splits.merge(paths, on=["id", "part"])            # add the file path to each row
    keep = (table["part"] == "segmentation") & (table["dataset"] == dataset) & (table["split"] == split)
    return table[keep].reset_index(drop=True)


def mask_path(image_path):
    """The mask has the same file name, in the sibling folder whose name has 'mask' or 'ground' in it
    (HyperKvasir: images/ -> masks/; KvasirCapsule-SEG: the same rule, as in clean_data.py)."""
    image_path = ROOT / image_path
    for folder in sorted(image_path.parent.parent.iterdir()):
        if folder.is_dir() and ("mask" in folder.name.lower() or "ground" in folder.name.lower()):
            return folder / image_path.name
    raise FileNotFoundError(f"No mask folder next to {image_path.parent}")


# The same random flip and rotation for image and mask (the mask is rotated with nearest-neighbour,
# so it stays 0/1); colour jitter changes the image only. Validation and test images are never augmented.
AUGMENT = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                      v2.RandomRotation(15), v2.ColorJitter(0.1, 0.1, 0.1)])


class SegDataset(torch.utils.data.Dataset):
    """Image tensor (3 x 256 x 256, normalised) and mask tensor (1 x 256 x 256, values 0 or 1)."""

    def __init__(self, dataset, split, augment=False):
        self.rows = load_seg_table(dataset, split)
        self.augment = augment                  # True only for the training set

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # Step 1: open and resize; the mask uses nearest-neighbour (no new grey values) and is then
        # thresholded at 128 -> pure 0 / 1 (the JPEG masks already have some grey pixels)
        path = self.rows.loc[i, "path"]
        image = Image.open(ROOT / path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        mask = Image.open(mask_path(path)).convert("L").resize((SIZE, SIZE), Image.NEAREST)
        image = tv_tensors.Image(v2.functional.pil_to_tensor(image))                     # 3 x H x W, 0-255
        mask = tv_tensors.Mask((v2.functional.pil_to_tensor(mask) >= 128).to(torch.uint8))  # 1 x H x W, 0/1
        # Step 2: training only: random changes, the same for image and mask
        if self.augment:
            image, mask = AUGMENT(image, mask)
        # Step 3: image to 0-1 and ImageNet normalisation; mask to float
        image = v2.functional.normalize(image.float() / 255, MEAN, STD)
        return image, mask.float()
