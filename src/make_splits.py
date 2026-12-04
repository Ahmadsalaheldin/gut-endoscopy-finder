# Make ONE split table for the whole project: every image gets train, val, test, or test-only.
# Rules: fixed seed; HyperKvasir near-duplicate groups stay together and are split class by class;
# Kvasir-Capsule is split by video; a polyp image and its segmentation copy share one split;
# Kvasir-Capsule Polyp and KvasirCapsule-SEG images are test-only.
# Reads results/clean_images.csv (made by clean_data.py).
# Writes results/splits.csv, results/split_counts.csv, results/split_counts.png
# Run:  python src/make_splits.py
# Research project only, not a diagnostic tool.

from pathlib import Path                        # built-in: file and folder paths
import numpy as np                              # arrays of numbers
import pandas as pd                             # tables
import matplotlib.pyplot as plt                 # figures

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above src/)
RESULTS = ROOT / "results"
SEED = 42                                       # fixed random seed: same split every run
TRAIN, VAL = 0.70, 0.85                         # first 70% train, next 15% val, last 15% test

# Read the clean image list; keep IDs and video names as text
data = pd.read_csv(RESULTS / "clean_images.csv", dtype={"id": str, "video": str})
data["split"] = ""


def cut(sizes):
    """Given shuffled items and their image counts, label them train / val / test by running share."""
    share = sizes.cumsum() / sizes.sum()        # running share of images, from near 0 up to 1
    return pd.Series(np.select([share <= TRAIN, share <= VAL], ["train", "val"], "test"), index=sizes.index)


# Step 1: HyperKvasir: shuffle the near-duplicate groups, then split them class by class.
# A polyp image and its segmentation copy are in the same group, so they get the same split.
hyper = data[data["dataset"] == "hyperkvasir"]
groups = hyper.groupby("group").agg(cls=("class", "first"), images=("id", "size"))
groups = groups.sample(frac=1, random_state=SEED)
group_split = groups.groupby("cls", group_keys=False)["images"].apply(cut)
data.loc[hyper.index, "split"] = hyper["group"].map(group_split)

# Step 2: Kvasir-Capsule: split whole videos, so frames of one video never sit in two splits.
# Try seeds until every class has frames in train, val and test.
capsule = data[(data["dataset"] == "kvasir_capsule") & ~data["test_only"]]
videos = capsule.groupby("video").size()        # number of frames per video
for seed in range(SEED, SEED + 1000):
    video_split = cut(videos.sample(frac=1, random_state=seed))
    splits_per_class = capsule["video"].map(video_split).groupby(capsule["class"]).nunique()
    if (splits_per_class == 3).all():
        break
print("Kvasir-Capsule video split uses seed", seed)
if not (splits_per_class == 3).all():
    print("WARNING: missing from at least one split:", list(splits_per_class[splits_per_class < 3].index))
data.loc[capsule.index, "split"] = capsule["video"].map(video_split)

# Step 3: Kvasir-Capsule Polyp and KvasirCapsule-SEG: only ever used for testing
data.loc[data["test_only"], "split"] = "test-only"

# Step 4: leakage check: one image (ID) must have the same split everywhere
leaks = (data.groupby("id")["split"].nunique() > 1).sum()
print("Images with more than one split (must be 0):", leaks)

# Step 5: save the split table, used by every later script
data[["id", "dataset", "part", "class", "video", "split"]].to_csv(RESULTS / "splits.csv", index=False)

# Step 6: table of images per class per split
counts = data.pivot_table(index=["dataset", "part", "class"], columns="split",
                          values="id", aggfunc="count", fill_value=0)
counts = counts.reindex(columns=["train", "val", "test", "test-only"], fill_value=0)
counts["total"] = counts.sum(axis=1)
counts.to_csv(RESULTS / "split_counts.csv")
print(counts.to_string())                       # to_string(): print the whole table, no "..."

# Step 7: stacked bar chart, one panel per dataset and part
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "test-only": "#f2a600"}
panels = list(counts.groupby(level=["dataset", "part"]))
fig, axes = plt.subplots(len(panels), 1, figsize=(8, 1 + 0.35 * len(counts) + 0.6 * len(panels)),
                         height_ratios=[len(table) + 1 for _, table in panels], squeeze=False)
for ax, ((dataset, part), table) in zip(axes[:, 0], panels):
    labels = table.index.get_level_values("class")
    left = np.zeros(len(table))                 # where the next piece of each bar starts
    for split, color in COLORS.items():
        ax.barh(labels, table[split], left=left, color=color, edgecolor="white", linewidth=1, label=split)
        left += table[split].values
    ax.invert_yaxis()                           # first class at the top
    ax.set_title(f"{dataset} ({part})", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1, 0].set_xlabel("Number of images")
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.95))         # leave room at the top for the legend
fig.savefig(RESULTS / "split_counts.png", dpi=150)
plt.close(fig)
print("Done. See results/splits.csv and results/split_counts.csv")
