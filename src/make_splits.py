# Make ONE split table for the whole project: every image gets train, val, test, or test-only.
# Rules: fixed seed; HyperKvasir near-duplicate groups stay together and are split class by class;
# Kvasir-Capsule is split by whole video: a seeded random search + single-video moves and swaps bring every
# class as close as possible to 70/15/15 by frames (train gap counts 3x), with at least one video per class
# in train, val and test; near-duplicates across videos are kept in the first split and dropped from later ones;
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
WEIGHT = np.array([3.0, 1.0, 1.0])              # a gap in the train share counts 3 times as much
NO_VIDEO, LOW_TRAIN, MIN_TRAIN = 100.0, 10.0, 0.5   # penalties: class without a video in a split; train share < 0.5
N_RANDOM, COMPROMISE = 50_000, 0.05             # random tries; share gap above which we log a compromise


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


# 2a: one row per video, one column per class: number of frames (a unit is ONE video)
videos, classes = sorted(capsule["video"].unique()), sorted(capsule["class"].unique())
frames = (capsule.pivot_table(index="video", columns="class", values="id", aggfunc="count", fill_value=0)
          .reindex(index=videos, columns=classes, fill_value=0).to_numpy(float))
present = (frames > 0).astype(float)            # 1 if the video has this class
class_total = frames.sum(axis=0)                # frames per class
print(f"Kvasir-Capsule: {len(videos)} videos, {len(classes)} classes")


def cost(assignments):
    """Cost of many assignments at once (rows = assignments, values 0/1/2 = train/val/test per video).
    Per class: weighted gaps of its frame shares to 70/15/15 (train x3), + NO_VIDEO for each split
    without a video of the class (the hard rule), + LOW_TRAIN if its train share is below 0.5."""
    onehot = np.eye(3)[assignments]                            # assignments x videos x 3
    class_frames = np.einsum("avs,vc->acs", onehot, frames)    # frames per class per split
    class_videos = np.einsum("avs,vc->acs", onehot, present)   # videos per class per split
    share = class_frames / class_total[None, :, None]
    gap = (np.abs(share - TARGET) * WEIGHT).sum(axis=(1, 2))
    no_video = (class_videos == 0).sum(axis=(1, 2))
    low_train = (share[:, :, 0] < MIN_TRAIN).sum(axis=1)
    return gap + NO_VIDEO * no_video + LOW_TRAIN * low_train


# 2b: random search: many random assignments (70/15/15 chance per video), keep the cheapest
rng = np.random.default_rng(SEED)
tries = rng.choice(3, size=(N_RANDOM, len(videos)), p=TARGET)
scores = np.concatenate([cost(tries[i:i + 10_000]) for i in range(0, N_RANDOM, 10_000)])   # 10,000 at a time
best, best_score = tries[scores.argmin()].copy(), scores.min()
print(f"Random search: best cost {best_score:.3f} out of {N_RANDOM} tries")


def neighbours(assign):
    """Every assignment one step away: one video moved to another split, or two videos in
    different splits swapped."""
    out = []
    for v in range(len(assign)):
        for s in range(3):
            if s != assign[v]:
                moved = assign.copy()
                moved[v] = s
                out.append(moved)
        for w in range(v + 1, len(assign)):
            if assign[w] != assign[v]:
                swapped = assign.copy()
                swapped[v], swapped[w] = assign[w], assign[v]
                out.append(swapped)
    return np.array(out)


# 2c: local improvement: take the best move or swap while it lowers the cost
while True:
    options = neighbours(best)
    option_scores = cost(options)
    if option_scores.min() >= best_score - 1e-9:
        break                                                  # nothing improves: stop
    best, best_score = options[option_scores.argmin()], option_scores.min()
print(f"After single-video moves and swaps: cost {best_score:.3f}")
video_split = dict(zip(videos, [SPLITS[s] for s in best]))
data.loc[capsule.index, "split"] = capsule["video"].map(video_split)

# 2d: near-duplicate groups that ended up in more than one split: keep the copies in the first split
#     (order train, val, test), drop the copies in later splits. Groups inside one video are already together.
rank = data.loc[capsule.index, "split"].map({"train": 0, "val": 1, "test": 2})
first = rank.groupby(capsule["group"]).transform("min")      # the first split each group appears in
dropped = capsule.loc[rank > first]
data = data.drop(dropped.index)
notes = []
for cls, n in dropped["class"].value_counts().sort_index().items():
    total = int((capsule["class"] == cls).sum())
    notes.append({"step": "Kvasir-Capsule: near-duplicates across videos dropped from val/test",
                  "count_before": total, "count_after": total - n,
                  "reason": f"{cls}: {n} images had a near-duplicate in an earlier split (train before val before test)"})
print(f"Near-duplicates across splits dropped: {len(dropped)}", dropped["class"].value_counts().to_dict())

# 2e: before / after table: frames per class per split (after = after the dropping), and shares
kept = data[(data["dataset"] == "kvasir_capsule") & data["split"].isin(SPLITS)]
before = capsule.assign(split=greedy_split()).pivot_table(index="class", columns="split", values="id",
                                                          aggfunc="count", fill_value=0)
after = kept.pivot_table(index="class", columns="split", values="id", aggfunc="count", fill_value=0)
before, after = [t.reindex(index=classes, columns=SPLITS, fill_value=0) for t in (before, after)]
compare = pd.concat({"before": before, "after": after}, axis=1)
for s in SPLITS:
    compare[("after", f"{s}_share")] = (after[s] / after.sum(axis=1)).round(3)
compare[("after", "dropped")] = dropped["class"].value_counts().reindex(classes, fill_value=0)
compare.to_csv(RESULTS / "split_capsule_before_after.csv")
print("Kvasir-Capsule frames per class per split, before (old greedy) and after (search + dropping)")
print(compare.to_string())
for cls in classes:
    for s in SPLITS:
        if after.loc[cls, s] < 1:
            print(f"WARNING: {cls} has no image left in {s}")

# 2f: classes that cannot get close to 70/15/15 with whole videos: note the compromise in the cleaning log
shares = after.div(after.sum(axis=1), axis=0)
largest = capsule.groupby(["class", "video"]).size().groupby("class").max()   # biggest single video per class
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
    log = log[~log["step"].str.startswith("Kvasir-Capsule split compromise")
              & ~log["step"].str.startswith("Kvasir-Capsule: near-duplicates across videos")]
    pd.concat([log, pd.DataFrame(notes)], ignore_index=True).to_csv(log_file, index=False)

# Step 3: Kvasir-Capsule Polyp and KvasirCapsule-SEG: only ever used for testing
data.loc[data["test_only"], "split"] = "test-only"

# Step 4: leakage check: one image (ID) must have the same split everywhere
leaks = (data.groupby("id")["split"].nunique() > 1).sum()
print("Images with more than one split (must be 0):", leaks)
split_groups = (data[data["split"] != "test-only"].groupby("group")["split"].nunique() > 1).sum()
print("Near-duplicate groups in more than one of train/val/test (must be 0):", split_groups)

# Step 4b: Kvasir-Capsule videos per class per split (every class needs at least 1 in each)
kc = data[(data["dataset"] == "kvasir_capsule") & data["split"].isin(SPLITS)]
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
