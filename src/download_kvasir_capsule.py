# Download the Kvasir-Capsule labelled images from the official Google Drive folder
# and unpack them into data/kvasir_capsule/. Videos are skipped.
# Run from anywhere:  python src/download_kvasir_capsule.py

import tarfile                                  # built-in Python tool to open .tar.gz files
from pathlib import Path                        # built-in tool for file and folder paths
import gdown                                    # downloads files from Google Drive

# The project folder is one level above this script (src/ -> project root)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "kvasir_capsule"   # where the .tar.gz files are saved
OUT_DIR = ROOT / "data" / "kvasir_capsule"           # where the images are unpacked

# Official Kvasir-Capsule Google Drive folder
FOLDER_ID = "18vEHN1CG7oNFKdT2NmhtJjrFhb3tLG1Z"

# Step 1: list every file in the Drive folder WITHOUT downloading anything
files = gdown.download_folder(id=FOLDER_ID, output=str(RAW_DIR), skip_download=True)

# Step 2: keep only the files inside labelled_images/ (14 .tar.gz, one per class)
wanted = [f for f in files if f.path.startswith("labelled_images/")]
print("Found", len(wanted), "files in labelled_images/ (expected 14)")

for f in wanted:
    # Step 3: download one class archive (resume=True skips finished files)
    Path(f.local_path).parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=f.id, output=f.local_path, resume=True)

    # Step 4: unpack it into data/kvasir_capsule/
    # filter="data" blocks unsafe paths inside the archive
    print("Unpacking", f.path)
    with tarfile.open(f.local_path) as t:
        t.extractall(OUT_DIR, filter="data")

print("Done. Images are in", OUT_DIR)
