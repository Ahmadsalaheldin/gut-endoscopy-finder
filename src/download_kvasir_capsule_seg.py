# Download KvasirCapsule-SEG (55 capsule polyp images + masks, Part B test only)
# and unzip it into data/kvasir_capsule_seg/.
# Run from anywhere:  python src/download_kvasir_capsule_seg.py

import ssl                                      # built-in Python tool for secure (https) connections
import zipfile                                  # built-in Python tool to open .zip files
import urllib.error                             # built-in Python download errors
import urllib.request                           # built-in Python tool to download from a URL
from pathlib import Path                        # built-in tool for file and folder paths

# The project folder is one level above this script (src/ -> project root)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"                 # where the .zip file is saved
OUT_DIR = ROOT / "data" / "kvasir_capsule_seg"  # where the images are unzipped

# Direct link to the zip (2.66 MB).
# Checked on 2026-12-04: this is the link on https://datasets.simula.no/kvasir-capsule-seg/
URL = "https://datasets.simula.no/downloads/kvasir-capsule-seg.zip"

# Make the folders if they do not exist yet
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: use a zip already in data/raw/ if there is one
# (* also matches names a browser makes, like "kvasir-capsule-seg (2).zip")
found = sorted(RAW_DIR.glob("kvasir-capsule-seg*.zip"))
if found:
    zip_path = found[0]
    print("Using the zip already in data/raw/:", zip_path.name)
else:
    # No zip yet: download it
    zip_path = RAW_DIR / "kvasir-capsule-seg.zip"
    print("Downloading", URL)
    try:
        urllib.request.urlretrieve(URL, zip_path)
    except urllib.error.URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise                               # a different problem: show the normal error
        # The website's security certificate could not be checked.
        # We do NOT turn the check off; we ask for a manual download instead.
        print("Download failed: the website's security certificate could not be verified.")
        print("Please download the zip in a browser from:", URL)
        print("and put it in:", RAW_DIR)
        print("Then run this script again.")
        raise SystemExit(1)                     # stop with an error code

# Step 2: unzip it into data/kvasir_capsule_seg/
print("Unzipping", zip_path.name)
with zipfile.ZipFile(zip_path) as z:
    z.extractall(OUT_DIR)

print("Done. Images are in", OUT_DIR)
