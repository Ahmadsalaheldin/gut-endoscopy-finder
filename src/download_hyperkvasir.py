# Download HyperKvasir (labeled images + segmented polyps) from Hugging Face
# and unzip it into data/hyperkvasir/.
# Run from anywhere:  python src/download_hyperkvasir.py

import zipfile                                  # built-in Python tool to open .zip files
from pathlib import Path                        # built-in tool for file and folder paths
from huggingface_hub import hf_hub_download     # downloads one file from Hugging Face

# The project folder is one level above this script (src/ -> project root)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"                 # where the .zip files are saved
OUT_DIR = ROOT / "data" / "hyperkvasir"         # where the images are unzipped

# The Hugging Face dataset and the two files we need from it
REPO_ID = "SimulaMet-HOST/HyperKvasir"
FILES = [
    "hyper-kvasir-labeled-images.zip",          # Part A: 10,662 images, 23 classes (3.9 GB)
    "hyper-kvasir-segmented-images.zip",        # Part B: 1,000 polyp images + masks (46 MB)
]

# Make the folders if they do not exist yet
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

for name in FILES:
    # Step 1: download the zip (skipped if it is already in data/raw/)
    print("Downloading", name)
    zip_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=name,
        repo_type="dataset",                    # it is a dataset, not a model
        local_dir=RAW_DIR,                      # save it in data/raw/
    )

    # Step 2: unzip it into data/hyperkvasir/
    print("Unzipping", name)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(OUT_DIR)

print("Done. Images are in", OUT_DIR)
