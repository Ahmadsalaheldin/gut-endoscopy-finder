# Download KvasirCapsule-SEG (55 capsule polyp images + masks, Part B test only)
# and unzip it into data/kvasir_capsule_seg/.
# Run from anywhere:  python src/download_kvasir_capsule_seg.py

import zipfile                                  # built-in Python tool to open .zip files
import urllib.request                           # built-in Python tool to download from a URL
from pathlib import Path                        # built-in tool for file and folder paths

# The project folder is one level above this script (src/ -> project root)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"                 # where the .zip file is saved
OUT_DIR = ROOT / "data" / "kvasir_capsule_seg"  # where the images are unzipped

# Direct link to the zip (2.66 MB).
# Checked on 2026-12-04: this is the link on https://datasets.simula.no/kvasir-capsule-seg/
URL = "https://datasets.simula.no/downloads/kvasir-capsule-seg.zip"
zip_path = RAW_DIR / "kvasir-capsule-seg.zip"

# Make the folders if they do not exist yet
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: download the zip (skipped if it is already there)
if not zip_path.exists():
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, zip_path)

# Step 2: unzip it into data/kvasir_capsule_seg/
print("Unzipping", zip_path.name)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(OUT_DIR)

print("Done. Images are in", OUT_DIR)
