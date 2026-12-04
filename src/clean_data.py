# Clean the data before splitting, and log every step with the count before and after.
# Checks: unreadable files, exact duplicates, the same image in two classes,
# chosen / dropped / merged classes, near-duplicates, and segmentation masks.
# Writes: results/cleaning_log.csv, results/clean_images.csv,
#         results/capsule_class_videos.csv, results/duplicate_examples.png
# Run after the data is unzipped into data/:  python src/clean_data.py
# Research project only, not a diagnostic tool.

import hashlib                                  # built-in: fingerprint (MD5) of a file's bytes
from pathlib import Path                        # built-in: file and folder paths
import numpy as np                              # arrays of numbers
import pandas as pd                             # tables
import matplotlib.pyplot as plt                 # figures
from PIL import Image                           # open images

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above src/)
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 42                                       # fixed random seed: same result every run
IMAGE_TYPES = {".jpg", ".png"}

# HyperKvasir: folder name -> class name we use. Folders not listed here are dropped.
HYPER_CLASSES = {
    "polyps": "polyps",
    "pylorus": "pylorus",
    "cecum": "cecum",
    "z-line": "z-line",
    "esophagitis-a": "esophagitis",             # esophagitis grades merged into one class
    "esophagitis-b-d": "esophagitis",
    "ulcerative-colitis-grade-0-1": "ulcerative-colitis",   # all six grades merged into one class
    "ulcerative-colitis-grade-1": "ulcerative-colitis",
    "ulcerative-colitis-grade-1-2": "ulcerative-colitis",
    "ulcerative-colitis-grade-2": "ulcerative-colitis",
    "ulcerative-colitis-grade-2-3": "ulcerative-colitis",
    "ulcerative-colitis-grade-3": "ulcerative-colitis",
}

# Kvasir-Capsule class rules
CAPSULE_CHOSEN = ["Normal clean mucosa", "Ileocecal valve", "Pylorus", "Angiectasia", "Ulcer",
                  "Erosion", "Blood - fresh", "Foreign body", "Lymphangiectasia"]
CAPSULE_QUALITY = ["Reduced mucosal view"]      # an image-quality label, not a finding
CAPSULE_TEST_ONLY = ["Polyp"]                   # only 55 images: used for testing, never for training
CAPSULE_SHARED = ["Pylorus"]                    # also a HyperKvasir class: useful for the cross-dataset test
MIN_IMAGES, MIN_VIDEOS = 100, 3                 # 3 videos = one each for train, val and test
NORMAL, NORMAL_TARGET = "Normal clean mucosa", 3000

log_rows = []                                   # one row per cleaning step


def log(step, before, after, reason):
    """Add one row to the cleaning log and print it."""
    log_rows.append({"step": step, "count_before": before, "count_after": after, "reason": reason})
    print(f"{step}: {before} -> {after}  ({reason})")


def list_images(folder, dataset, skip=None):
    """Table of every image file in a folder; 'folder' is the class folder it sits in."""
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in IMAGE_TYPES and not (skip and skip in path.parts):
            rows.append({"dataset": dataset, "folder": path.parent.name,
                         "path": path.relative_to(ROOT).as_posix()})
    return pd.DataFrame(rows)


def fingerprints(path):
    """Return (MD5 of the file, average hash), or (None, None) if the image cannot be opened."""
    try:
        with Image.open(ROOT / path) as img:
            small = img.convert("L").resize((8, 8))   # convert() reads the whole file; broken files fail here
    except Exception:
        return None, None
    pixels = np.array(small)                          # 8x8 grey values
    bits = (pixels > pixels.mean()).flatten()         # 64 bits: brighter than average or not
    ahash = "".join("1" if b else "0" for b in bits)  # images that look alike get the same 64 bits
    md5 = hashlib.md5((ROOT / path).read_bytes()).hexdigest()   # identical files get the same MD5
    return md5, ahash


def check_masks(image_dir, mask_dir, dataset, class_name):
    """Check that every image has a readable mask of the same size. Return the good pairs."""
    images_ = {p.name: p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES}
    masks = {p.name: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES}
    names = sorted(images_.keys() & masks.keys())     # file names found in both folders
    log(f"{dataset} segmentation: image-mask pairs", len(images_), len(names),
        f"{len(masks)} masks found; each image needs a mask with the same file name")
    rows, grey, empty = [], 0, 0
    for name in names:
        rel_path = images_[name].relative_to(ROOT).as_posix()
        md5, ahash = fingerprints(rel_path)
        try:
            with Image.open(images_[name]) as im:
                width, height = im.size
            with Image.open(masks[name]) as m:
                mask = np.array(m.convert("L"))       # mask as grey values 0-255
        except Exception:
            continue                                  # image or mask cannot be opened: skip the pair
        if md5 is None or mask.shape != (height, width):
            continue                                  # broken image, or mask size differs: skip
        grey += ((mask > 20) & (mask < 235)).mean() > 0.01   # more than 1% in-between grey pixels
        empty += (mask > 127).sum() == 0                     # no white (polyp) pixel at all
        rows.append({"dataset": dataset, "part": "segmentation", "class": class_name, "folder": "",
                     "video": name.split("_")[0] if dataset == "kvasir_capsule" else "",
                     "path": rel_path, "md5": md5, "ahash": ahash})
    log(f"{dataset} segmentation: readable, same size", len(names), len(rows),
        "pair removed if the image or mask cannot be opened, or their sizes differ")
    log(f"{dataset} segmentation: masks not pure black/white", len(rows), len(rows),
        f"{grey} masks have over 1% grey pixels (JPEG); masks will be thresholded at 128")
    log(f"{dataset} segmentation: empty masks", len(rows), len(rows), f"{empty} masks have no polyp pixels")
    return pd.DataFrame(rows)


def count(dataset):
    """Number of classification images left for one dataset."""
    return (images["dataset"] == dataset).sum()


# Step 1: list every classification image (the segmentation copies are checked in step 9)
hyper = list_images(DATA / "hyperkvasir", "hyperkvasir", skip="segmented-images")
hyper["video"] = ""                             # HyperKvasir has no video information
capsule = list_images(DATA / "kvasir_capsule", "kvasir_capsule")
capsule["video"] = capsule["path"].map(lambda p: Path(p).name.split("_")[0])   # name starts with video ID
images = pd.concat([hyper, capsule], ignore_index=True)
log("Found: HyperKvasir labeled images", len(hyper), len(hyper), "all .jpg/.png files in the class folders")
log("Found: Kvasir-Capsule labelled images", len(capsule), len(capsule), "all .jpg/.png files in the class folders")

# Step 2: open every image; remove the ones that cannot be opened
print("Opening every image (this takes several minutes)...")
prints = [fingerprints(p) for p in images["path"]]
images["md5"] = [p[0] for p in prints]
images["ahash"] = [p[1] for p in prints]
unreadable = images["md5"].isna()
for p in images.loc[unreadable, "path"]:
    print("  unreadable:", p)
before = len(images)
images = images[~unreadable]
log("Remove unreadable files", before, len(images), "Pillow could not open the image")

# Step 3: exact duplicates (same file bytes). Keep a few pairs for the example figure.
pairs = []
copies = images[images.duplicated("md5", keep=False)]
for _, group in list(copies.groupby("md5"))[:3]:
    pairs.append((group["path"].iloc[0], group["path"].iloc[1], "exact duplicate"))
before = len(images)
images = images.drop_duplicates(["md5", "folder"])        # same bytes, same class: keep one copy
log("Remove exact duplicates in the same class", before, len(images), "same file bytes (MD5); one copy kept")

# Step 4: the same file in two different class folders: the label is unclear, remove every copy
before = len(images)
in_two_classes = images.groupby("md5")["folder"].transform("nunique") > 1
images = images[~in_two_classes].copy()        # .copy(): a new table we can add columns to
log("Remove images found in two classes", before, len(images), "same file bytes in two class folders; all copies removed")

# Step 5: HyperKvasir: keep the 6 chosen classes, merge grades
is_hyper = images["dataset"] == "hyperkvasir"
images["class"] = images["folder"]                         # by default the class is the folder name
images.loc[is_hyper, "class"] = images.loc[is_hyper, "folder"].map(HYPER_CLASSES)   # empty if not chosen
dropped = images.loc[images["class"].isna(), "folder"].value_counts()
before = count("hyperkvasir")
images = images[images["class"].notna()]
log("HyperKvasir: keep 6 classes", before, count("hyperkvasir"),
    "dropped (dye shortcut, bowel-prep rating, camera view, not a finding, or too few images): "
    + ", ".join(f"{name} {n}" for name, n in dropped.items()))
log("HyperKvasir: merge grades", count("hyperkvasir"), count("hyperkvasir"),
    "esophagitis-a + esophagitis-b-d -> esophagitis; 6 ulcerative-colitis grades -> ulcerative-colitis")

# Step 6: Kvasir-Capsule: count images and videos per class, then choose the classes
capsule = images[images["dataset"] == "kvasir_capsule"]
stats = capsule.groupby("class").agg(images=("path", "size"), videos=("video", "nunique"))
few_videos = stats["videos"] < MIN_VIDEOS                 # too few videos for one in train, val and test
# test-only: Polyp, plus a shared class that has too few videos (still useful for the cross-dataset test)
test_only_classes = CAPSULE_TEST_ONLY + [c for c in CAPSULE_SHARED if c in stats.index and few_videos[c]]
other_ok = (stats["images"] >= MIN_IMAGES) & ~few_videos & ~stats.index.isin(CAPSULE_QUALITY)
stats["test_only"] = stats.index.isin(test_only_classes)
stats["kept"] = (stats.index.isin(CAPSULE_CHOSEN) & ~few_videos) | other_ok | stats["test_only"]
stats.to_csv(RESULTS / "capsule_class_videos.csv")         # images and videos per class
print(stats.to_string())
print("Chosen classes not found (check the folder names):", set(CAPSULE_CHOSEN) - set(stats.index))
for name in CAPSULE_CHOSEN:                                # a chosen class with too few videos is logged, not hidden
    if name in stats.index and few_videos[name]:
        n, v = stats.loc[name, "images"], stats.loc[name, "videos"]
        if name in test_only_classes:
            log(f"Kvasir-Capsule: {name} from only {v} videos", n, n,
                "made test-only: needs >= 3 videos for train/val/test; kept for the cross-dataset test")
        else:
            log(f"Kvasir-Capsule: {name} from only {v} videos", n, 0,
                "dropped: needs >= 3 videos to have one in train, val and test")
drop = (images["dataset"] == "kvasir_capsule") & ~images["class"].isin(stats.index[stats["kept"]])
dropped = images.loc[drop, "class"].value_counts()
before = count("kvasir_capsule")
images = images[~drop].copy()
log("Kvasir-Capsule: keep chosen classes", before, count("kvasir_capsule"),
    f"kept the chosen classes with >= {MIN_VIDEOS} videos, test-only {test_only_classes}, and other findings "
    f"with >= {MIN_IMAGES} images from >= {MIN_VIDEOS} videos; dropped: "
    + ", ".join(f"{name} {n}" for name, n in dropped.items()))
images["test_only"] = (images["dataset"] == "kvasir_capsule") & images["class"].isin(test_only_classes)

# Step 7: Kvasir-Capsule: keep about 3,000 Normal frames, the same number from every video
normal = images[(images["dataset"] == "kvasir_capsule") & (images["class"] == NORMAL)]
per_video = int(np.ceil(NORMAL_TARGET / normal["video"].nunique()))
kept = normal.sample(frac=1, random_state=SEED).groupby("video").head(per_video)   # shuffle, then take the first few per video
images = images.drop(normal.index.difference(kept.index))
log("Kvasir-Capsule: reduce Normal clean mucosa", len(normal), len(kept),
    f"random frames, at most {per_video} from each of {normal['video'].nunique()} videos")

# Step 8: near-duplicates: images with the same average hash look almost the same.
# They are not removed, but each group will be kept in one split.
images["id"] = images["dataset"] + "/" + images["path"].map(lambda p: Path(p).stem)   # one ID per image
images["group"] = images["dataset"] + "_" + images["ahash"]
for dataset in ["hyperkvasir", "kvasir_capsule"]:
    part = images[images["dataset"] == dataset]
    sizes = part.groupby("group").size()
    two_classes = (part.groupby("group")["class"].nunique() > 1).sum()
    two_videos = (part.groupby("group")["video"].nunique() > 1).sum()
    log(f"{dataset}: near-duplicates (same average hash)", len(part), len(part),
        f"{(sizes > 1).sum()} groups with {sizes[sizes > 1].sum()} images, kept together in one split; "
        f"{two_classes} groups mix two classes, {two_videos} mix two videos")
near = images[(images["dataset"] == "hyperkvasir") & images.duplicated("group", keep=False)]
for _, group in list(near.groupby("group"))[:3]:
    pairs.append((group["path"].iloc[0], group["path"].iloc[1], "near-duplicate"))

# Step 9: segmentation images and masks
seg_dir = next((DATA / "hyperkvasir").rglob("segmented-images"))     # wherever it was unzipped
hyper_seg = check_masks(seg_dir / "images", seg_dir / "masks", "hyperkvasir", "polyps")
kseg = DATA / "kvasir_capsule_seg"
folders = [p for p in kseg.rglob("*") if p.is_dir()]
print("KvasirCapsule-SEG folders:", [p.relative_to(kseg).as_posix() for p in folders])  # layout not verified yet
k_images = next(p for p in folders if p.name.lower() == "images")
k_masks = next(p for p in folders if "mask" in p.name.lower() or "ground" in p.name.lower())
capsule_seg = check_masks(k_images, k_masks, "kvasir_capsule", "Polyp")

# Step 10: give each segmentation image the same ID and group as its classification copy
seg = pd.concat([hyper_seg, capsule_seg], ignore_index=True)
seg["id"] = seg["dataset"] + "/" + seg["path"].map(lambda p: Path(p).stem)
id_to_group = images.drop_duplicates("id").set_index("id")["group"]
seg["group"] = seg["id"].map(id_to_group).fillna(seg["dataset"] + "_" + seg["ahash"])
seg["test_only"] = seg["dataset"] == "kvasir_capsule"     # KvasirCapsule-SEG is for testing only
for dataset in ["hyperkvasir", "kvasir_capsule"]:
    part = seg[seg["dataset"] == dataset]
    log(f"{dataset} segmentation: also a classification image", len(part), part["id"].isin(images["id"]).sum(),
        "same file name -> same ID -> same split in Part A and Part B")

# Step 11: put classification and segmentation rows together; each (ID, part) must be unique
images["part"] = "classification"
everything = pd.concat([images, seg], ignore_index=True)
before = len(everything)
everything = everything.drop_duplicates(["id", "part"])
log("Check: one row per image and part", before, len(everything), "two different files with the same name would share an ID")
for (dataset, part), n in everything.groupby(["dataset", "part"]).size().items():
    log(f"Final: {dataset} {part}", n, n, "images going into the split")

# Step 12: save the clean image list and the cleaning log
columns = ["id", "dataset", "part", "class", "video", "group", "test_only", "path"]
everything[columns].to_csv(RESULTS / "clean_images.csv", index=False)
pd.DataFrame(log_rows).to_csv(RESULTS / "cleaning_log.csv", index=False)

# Step 13: figure with example duplicate pairs, side by side
if pairs:
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 3 * len(pairs)), squeeze=False)
    for row, (path_a, path_b, kind) in enumerate(pairs):
        for col, path in enumerate([path_a, path_b]):
            ax = axes[row][col]
            ax.imshow(Image.open(ROOT / path))
            ax.set_title(f"{kind}\n{Path(path).parent.name}/{Path(path).name[:14]}...", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "duplicate_examples.png", dpi=150)
    plt.close(fig)
else:
    print("No duplicates found, so no example figure.")
print("Done. See results/cleaning_log.csv")
