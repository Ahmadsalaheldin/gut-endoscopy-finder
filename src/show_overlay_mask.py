# Figure of 12 HyperKvasir images (2 per class) with the overlay rectangles painted black.
# If OVERLAY_BOX (a list of rectangles) in src/data.py is not set yet, it shows the images unmasked with a 10% grid,
# so the box can be chosen from the picture.
# Run:  python src/show_overlay_mask.py                      (images from the split table, train split)
#       python src/show_overlay_mask.py --folder <folder>    (any folder of sample .jpg files)
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import data                                     # our data.py: OVERLAY_BOX, open_image, load_table

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--folder", default=None)                  # optional folder of sample images
parser.add_argument("--results", default=str(data.RESULTS))
args = parser.parse_args()

# Step 2: pick 12 images: from the folder, or 2 per class from the training split (fixed seed)
if args.folder:
    paths = sorted(Path(args.folder).glob("*.jpg"))[:12]
    titles = [p.name[:20] for p in paths]
else:
    table = data.load_table("hyperkvasir")
    chosen = table[table["split"] == "train"].groupby("class").sample(2, random_state=42)
    paths, titles = list(chosen["path"]), list(chosen["class"])

# Step 3: draw them in a 3 x 4 grid, masked (or with a grid if the box is not chosen yet)
masked = bool(data.OVERLAY_BOX)                 # True once the rectangles are set
fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
for ax, path, title in zip(axes.flat, paths, titles):
    image = data.open_image(path, mask_overlay=masked)
    ax.imshow(image)
    if not masked:                              # 10% grid lines to help choose the box
        w, h = image.size
        for k in range(1, 10):
            ax.axvline(k * w / 10, color="white", linewidth=0.5, alpha=0.6)
            ax.axhline(k * h / 10, color="white", linewidth=0.5, alpha=0.6)
    ax.set_title(f"{title} ({image.size[0]}x{image.size[1]})", fontsize=10)
    ax.axis("off")
for ax in list(axes.flat)[len(paths):]:
    ax.axis("off")                              # empty panels if fewer than 12 images
state = f"{len(data.OVERLAY_BOX)} overlay rectangles painted black" if masked else "box NOT chosen yet: 10% grid"
fig.suptitle(f"HyperKvasir overlay mask check ({state})", fontsize=14)
fig.tight_layout()
out = Path(args.results) / ("overlay_mask_examples.png" if masked else "overlay_samples_grid.png")
fig.savefig(out, dpi=110)
print("Saved", out)
