# Pick the website's example images: a few HyperKvasir images per class, from the TEST split only
# (never used for training or tuning). Copies them (at most 512 pixels a side) to app/examples/ and writes
# app/examples/examples.csv (file, class, id). The website shows only the images listed there.
# The images stay local (.gitignore); examples.csv is committed.
# Credit: HyperKvasir, Borgli et al., Scientific Data 7, 283 (2020), CC BY 4.0.
# Run:  python src/select_examples.py --per_class 2
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import pandas as pd
from data import ROOT, load_table, open_image

parser = argparse.ArgumentParser()
parser.add_argument("--per_class", type=int, default=2)
parser.add_argument("--out", default=str(ROOT / "app" / "examples"))
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

# Step 1: the test split of HyperKvasir; a fixed random choice per class (seed 42)
test = load_table("hyperkvasir")
test = test[test["split"] == "test"]
picked = pd.concat(group.sample(min(args.per_class, len(group)), random_state=42)
                   for _, group in test.groupby("class"))
assert (picked["split"] == "test").all(), "only test images may be examples"

# Step 2: copy each one (smaller, as JPEG) and list it
rows = []
for number, (_, row) in enumerate(picked.iterrows()):
    image = open_image(row["path"])                            # the original picture (no overlay masking)
    image.thumbnail((512, 512))
    file = f"{row['class']}_{number + 1}.jpg"                  # e.g. polyps_5.jpg
    image.save(out / file, quality=90)
    rows.append({"file": file, "class": row["class"], "id": row["id"]})
pd.DataFrame(rows).to_csv(out / "examples.csv", index=False)
print(f"Saved {len(rows)} test-split examples to {out} and examples.csv")
