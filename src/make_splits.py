# Make ONE split table for the whole project: every image gets train, val, test, or test-only.
# Rules: fixed seed; HyperKvasir near-duplicate groups stay together and are split class by class;
# Kvasir-Capsule is split by video (every class gets a video in train, val and test); a polyp image and its segmentation copy share one split;
# Kvasir-Capsule Polyp and KvasirCapsule-SEG images are test-only.
# Reads results/clean_images.csv (made by clean_data.py).
# Writes results/splits.csv, results/split_counts.csv, results/split_counts.png,
#        results/split_videos_per_class.csv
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
capsule = data[(data["dataset"] == "kvasir_capsule") & ~data["test_only"]]
frames = capsule.groupby("video").size()                       # number of frames per video
videos_of = capsule.groupby("class")["video"].apply(set)       # the videos each class appears in
order = list(frames.sample(frac=1, random_state=SEED).index)   # all videos in a fixed random order
video_split = {}                                               # video -> split

# 2a: rarest class first: give every class one video in test, one in val and one in train
for cls in videos_of.map(len).sort_values(kind="stable").index:
    for split in ["test", "val", "train"]:
        if any(video_split.get(v) == split for v in videos_of[cls]):
            continue                                           # this class already has a video in this split
        free = [v for v in order if v in videos_of[cls] and v not in video_split]
        if free:
            video_split[free[0]] = split                       # first free video of this class
        else:
            print(f"WARNING: {cls} has no free video left for {split}")

# 2b: every other video goes to the split that is furthest below its 70/15/15 share of frames
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
for v in order:
    if v in video_split:
        continue
    done = {s: frames[[u for u in video_split if video_split[u] == s]].sum() for s in TARGET}
    video_split[v] = max(TARGET, key=lambda s: TARGET[s] * frames.sum() - done[s])
data.loc[capsule.index, "split"] = capsule["video"].map(video_split)

# Step 3: Kvasir-Capsule Polyp and KvasirCapsule-SEG: only ever used for testing
data.loc[data["test_only"], "split"] = "test-only"

# Step 4: leakage check: one image (ID) must have the same split everywhere
leaks = (data.groupby("id")["split"].nunique() > 1).sum()
print("Images with more than one split (must be 0):", leaks)

# Step 4b: Kvasir-Capsule videos per class per split (every class needs at least 1 in each)
kc = data.loc[capsule.index]
videos_table = (kc.groupby(["class", "split"])["video"].nunique().unstack(fill_value=0)
                .reindex(columns=["train", "val", "test"], fill_value=0))
videos_table.to_csv(RESULTS / "split_videos_per_class.csv")
print("Kvasir-Capsule: videos per class per split")
print(videos_table.to_string())
print("Kvasir-Capsule share of frames per split:", kc["split"].value_counts(normalize=True).round(3).to_dict())
missing = videos_table[(videos_table == 0).any(axis=1)]
if len(missing) > 0:
    print("WARNING: these classes have no video in at least one split:", list(missing.index))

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
