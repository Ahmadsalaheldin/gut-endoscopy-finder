# Make ONE split table for the whole project: every image gets train, val, test, or test-only.
# Rules: fixed seed; HyperKvasir near-duplicate groups stay together and are split class by class;
# Kvasir-Capsule is split by whole video: a seeded random search + single-video moves bring every class
# as close as possible to 70/15/15 by frames, with at least one video per class in train, val and test;
# a polyp image and its segmentation copy share one split;
# Kvasir-Capsule Polyp and KvasirCapsule-SEG images are test-only.
# Reads results/clean_images.csv (made by clean_data.py).
# Writes results/splits.csv, results/split_counts.csv, results/split_counts.png,
#        results/split_videos_per_class.csv, results/split_capsule_before_after.csv,
#        and adds any split compromise to results/cleaning_log.csv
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
# Search for the video assignment that brings EVERY class closest to 70/15/15 by frames.
capsule = data[(data["dataset"] == "kvasir_capsule") & ~data["test_only"]].copy()
SPLITS, TARGET = ["train", "val", "test"], np.array([0.70, 0.15, 0.15])
N_RANDOM, PENALTY, COMPROMISE = 20_000, 10.0, 0.05   # random tries; cost per class missing a split; allowed share gap


def greedy_split():
    """The OLD method (kept only for the 'before' table): one video per class per split, rarest class first,
    then each other video to the split furthest below its share of all frames."""
    frames = capsule.groupby("video").size()
    videos_of = capsule.groupby("class")["video"].apply(set)
    order = list(frames.sample(frac=1, random_state=SEED).index)
    video_split = {}
    for cls in videos_of.map(len).sort_values(kind="stable").index:
        for split in ["test", "val", "train"]:
            free = [v for v in order if v in videos_of[cls] and v not in video_split]
            if free and not any(video_split.get(v) == split for v in videos_of[cls]):
                video_split[free[0]] = split
    for v in order:
        if v not in video_split:
            done = {s: frames[[u for u in video_split if video_split[u] == s]].sum() for s in SPLITS}
            video_split[v] = max(SPLITS, key=lambda s: TARGET[SPLITS.index(s)] * frames.sum() - done[s])
    return capsule["video"].map(video_split)


# 2a: units that must move together: a video, joined with every other video that shares a
#     near-duplicate group with it (so a near-duplicate group always ends up in one split)
parent = {v: v for v in capsule["video"].unique()}


def root(v):
    """The unit a video belongs to (follow the links to the first video of the unit)."""
    while parent[v] != v:
        v = parent[v]
    return v


for videos in capsule.groupby("group")["video"].unique():
    for v in videos[1:]:
        parent[root(v)] = root(videos[0])                      # join the two units
capsule["unit"] = capsule["video"].map(root)
units, classes = sorted(capsule["unit"].unique()), sorted(capsule["class"].unique())
print(f"Kvasir-Capsule: {capsule['video'].nunique()} videos in {len(units)} units, {len(classes)} classes")

# 2b: two tables, one row per unit, one column per class: frames, and number of videos
frames = (capsule.pivot_table(index="unit", columns="class", values="id", aggfunc="count", fill_value=0)
          .reindex(index=units, columns=classes, fill_value=0).to_numpy(float))
videos = (capsule.groupby(["unit", "class"])["video"].nunique().unstack(fill_value=0)
          .reindex(index=units, columns=classes, fill_value=0).to_numpy(float))
class_total = frames.sum(axis=0)                               # frames per class


def cost(assignments):
    """Cost of many assignments at once (rows = assignments, values 0/1/2 = train/val/test per unit):
    sum over classes and splits of |share of the class's frames - target share|,
    plus PENALTY for every class that has no video in a split (the hard rule)."""
    onehot = np.eye(3)[assignments]                            # assignments x units x 3
    class_frames = np.einsum("aus,uc->acs", onehot, frames)    # frames per class per split
    class_videos = np.einsum("aus,uc->acs", onehot, videos)    # videos per class per split
    gap = np.abs(class_frames / class_total[None, :, None] - TARGET).sum(axis=(1, 2))
    return gap + PENALTY * (class_videos == 0).sum(axis=(1, 2))


# 2c: random search: many random assignments (70/15/15 chance per unit), keep the cheapest
rng = np.random.default_rng(SEED)
tries = rng.choice(3, size=(N_RANDOM, len(units)), p=TARGET)
scores = cost(tries)
best, best_score = tries[scores.argmin()].copy(), scores.min()
print(f"Random search: best cost {best_score:.3f} out of {N_RANDOM} tries")

# 2d: local improvement: move one unit to another split while that lowers the cost
improved = True
while improved:
    improved = False
    for u in range(len(units)):
        for s in range(3):
            trial = best.copy()
            trial[u] = s
            score = cost(trial[None])[0]
            if score < best_score - 1e-9:                      # strictly better: keep the move
                best, best_score, improved = trial, score, True
print(f"After moving single videos: cost {best_score:.3f}")
unit_split = dict(zip(units, [SPLITS[s] for s in best]))
data.loc[capsule.index, "split"] = capsule["unit"].map(unit_split)

# 2e: before / after table: frames per class per split, and shares
before = capsule.assign(split=greedy_split()).pivot_table(index="class", columns="split", values="id",
                                                          aggfunc="count", fill_value=0)
after = data.loc[capsule.index].pivot_table(index="class", columns="split", values="id", aggfunc="count", fill_value=0)
before, after = [t.reindex(columns=SPLITS, fill_value=0) for t in (before, after)]
compare = pd.concat({"before": before, "after": after}, axis=1)
for s in SPLITS:
    compare[("after", f"{s}_share")] = (after[s] / after.sum(axis=1)).round(3)
compare.to_csv(RESULTS / "split_capsule_before_after.csv")
print("Kvasir-Capsule frames per class per split, before (old greedy) and after (search)")
print(compare.to_string())

# 2f: classes that cannot get close to 70/15/15 with whole videos: note the compromise in the cleaning log
shares = after.div(after.sum(axis=1), axis=0)
largest = capsule.groupby(["class", "video"]).size().groupby("class").max()   # biggest single video per class
notes = []
for cls in classes:
    if (shares.loc[cls] - TARGET).abs().max() > COMPROMISE:
        notes.append({"step": f"Kvasir-Capsule split compromise: {cls}", "count_before": int(after.loc[cls].sum()),
                      "count_after": int(after.loc[cls].sum()),
                      "reason": f"train/val/test = {'/'.join(str(int(n)) for n in after.loc[cls])} frames "
                                f"({'/'.join(f'{x:.0%}' for x in shares.loc[cls])}); best found with whole videos; "
                                f"largest single video has {largest[cls]} frames"})
        print("COMPROMISE:", notes[-1]["reason"], f"({cls})")
log_file = RESULTS / "cleaning_log.csv"
if log_file.exists():                                          # replace the notes of an earlier run
    log = pd.read_csv(log_file)
    log = log[~log["step"].str.startswith("Kvasir-Capsule split compromise")]
    pd.concat([log, pd.DataFrame(notes)], ignore_index=True).to_csv(log_file, index=False)

# Step 3: Kvasir-Capsule Polyp and KvasirCapsule-SEG: only ever used for testing
data.loc[data["test_only"], "split"] = "test-only"

# Step 4: leakage check: one image (ID) must have the same split everywhere
leaks = (data.groupby("id")["split"].nunique() > 1).sum()
print("Images with more than one split (must be 0):", leaks)
split_groups = (data[data["split"] != "test-only"].groupby("group")["split"].nunique() > 1).sum()
print("Near-duplicate groups in more than one of train/val/test (must be 0):", split_groups)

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
