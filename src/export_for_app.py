# Export a trained Part A checkpoint for the website: weights only + class names.
# Writes models/hyperkvasir_efficientnet_b0.pt (state_dict, about 16 MB) and models/classes.json.
# Run:  python src/export_for_app.py checkpoints/hyperkvasir_efficientnet_lr0.0003_bs32_do0.2_best.pt
# Research project only, not a diagnostic tool.

import argparse
import json
from pathlib import Path
import torch
from models_cls import build_efficientnet

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"

# Step 1: which checkpoint (a *_best.pt file written by train_cnn.py)
parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="path to a *_best.pt file from checkpoints/")
args = parser.parse_args()
checkpoint = Path(args.checkpoint)
saved = torch.load(checkpoint, map_location="cpu")

# Step 2: check the weights really fit an EfficientNet-B0 with this many classes (fails loudly if not)
model = build_efficientnet(len(saved["classes"]), saved["dropout"], pretrained=False)
model.load_state_dict(saved["model"])

# Step 3: save the weights only (no optimiser, no history) and the class names with where they came from
OUT.mkdir(exist_ok=True)
torch.save(model.state_dict(), OUT / "hyperkvasir_efficientnet_b0.pt")
info = {"classes": saved["classes"], "run": checkpoint.name.removesuffix("_best.pt"), "best_epoch": saved["epoch"]}
(OUT / "classes.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
size = (OUT / "hyperkvasir_efficientnet_b0.pt").stat().st_size / 1e6
print(f"Saved models/hyperkvasir_efficientnet_b0.pt ({size:.1f} MB) and models/classes.json: {info}")
