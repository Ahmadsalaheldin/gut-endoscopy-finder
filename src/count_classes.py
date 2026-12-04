# Count the images in every class of HyperKvasir and Kvasir-Capsule,
# save the counts as CSV tables and bar charts, and check them against the known totals.
# Run after the download scripts:  python src/count_classes.py

from collections import Counter                 # built-in tool that counts things
from pathlib import Path                        # built-in tool for file and folder paths
import pandas as pd                             # tables
import matplotlib.pyplot as plt                 # charts

# The project folder is one level above this script (src/ -> project root)
ROOT = Path(__file__).resolve().parent.parent
HYPER_DIR = ROOT / "data" / "hyperkvasir"       # made by download_hyperkvasir.py
CAPSULE_DIR = ROOT / "data" / "kvasir_capsule"  # made by download_kvasir_capsule.py
RESULTS = ROOT / "results"                      # tables and figures go here
RESULTS.mkdir(exist_ok=True)

IMAGE_TYPES = {".jpg", ".png"}                  # file endings we count as images


def count_images(folder, skip=None):
    """Count images per class. The class is the name of the folder the image sits in."""
    counts = Counter()
    for path in folder.rglob("*"):              # every file in every sub-folder
        if path.suffix.lower() not in IMAGE_TYPES:
            continue                            # not an image: ignore it
        if skip and skip in path.parts:
            continue                            # inside the folder we were told to skip
        counts[path.parent.name] += 1           # add 1 to this image's class
    # Turn the counts into a table, biggest class first
    table = pd.DataFrame(list(counts.items()),columns=["class", "images"])
    return table.sort_values("images", ascending=False, ignore_index=True)


def save_bar_chart(table, title, file_name):
    """Save a horizontal bar chart of images per class, with the count on each bar."""
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(table) + 1))
    bars = ax.barh(table["class"], table["images"], color="#257de0")
    ax.invert_yaxis()                           # biggest class at the top
    ax.bar_label(bars, padding=3, fontsize=8)   # write the count next to each bar
    ax.set_xlabel("Number of images")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)  # remove the extra box lines
    fig.tight_layout()                          # stop labels being cut off
    fig.savefig(RESULTS / file_name, dpi=150)
    plt.close(fig)                              # free the memory


def check(name, real, expected):
    """Print OK if a number is what we expect, or both numbers if it is not."""
    if real == expected:
        print(f"OK    {name}: {real}")
    else:
        print(f"DIFF  {name}: found {real}, expected {expected}")


# Step 1: HyperKvasir labeled images (skip the segmentation copies, counted in step 3)
hyper = count_images(HYPER_DIR, skip="segmented-images")
hyper.to_csv(RESULTS / "class_counts_hyperkvasir.csv", index=False)
save_bar_chart(hyper, "HyperKvasir: images per class", "class_balance_hyperkvasir.png")
check("HyperKvasir total images", hyper["images"].sum(), 10662)
check("HyperKvasir classes", len(hyper), 23)

# Step 2: Kvasir-Capsule labelled images
capsule = count_images(CAPSULE_DIR)
capsule.to_csv(RESULTS / "class_counts_kvasir_capsule.csv", index=False)
save_bar_chart(capsule, "Kvasir-Capsule: images per class", "class_balance_kvasir_capsule.png")
check("Kvasir-Capsule total images", capsule["images"].sum(), 47238)
check("Kvasir-Capsule classes", len(capsule), 14)

# Step 3: HyperKvasir segmentation, every image must have a mask with the same file name
seg_dir = next(HYPER_DIR.rglob("segmented-images"))        # find the folder wherever it was unzipped
images = {p.name for p in (seg_dir / "images").iterdir()}  # set of image file names
masks = {p.name for p in (seg_dir / "masks").iterdir()}    # set of mask file names
check("Segmentation images", len(images), 1000)
check("Segmentation masks", len(masks), 1000)
check("Images with a matching mask", len(images & masks), 1000)  # & keeps names in both sets
if images != masks:                             # show the names that do not match
    print("Images without a mask:", sorted(images - masks))
    print("Masks without an image:", sorted(masks - images))
