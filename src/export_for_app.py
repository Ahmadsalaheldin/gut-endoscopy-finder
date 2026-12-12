# Export a trained checkpoint for the website: weights only + a small info file.
#   EfficientNet-B0 (train_cnn.py) -> models/hyperkvasir_efficientnet_b0.pt + models/classes.json
#   ResNet50 (train_cnn.py)        -> models/hyperkvasir_resnet50.pt + models/hyperkvasir_resnet50.json
#   U-Net ResNet34 (train_seg.py)  -> models/polyp_unet_resnet34.pt + models/polyp_unet_resnet34.json
# Run:  python src/export_for_app.py checkpoints/hyperkvasir_efficientnet_lr0.0003_bs32_do0.2_best.pt
#       (optional: --out <folder>, default models/)
# Research project only, not a diagnostic tool.

import argparse
import json
from pathlib import Path
import torch
from models_cls import build_classifier
from saving import check_saved

ROOT = Path(__file__).resolve().parent.parent

# Step 1: which checkpoint (a *_best.pt file written by train_cnn.py or train_seg.py)
parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="path to a *_best.pt file from checkpoints/")
parser.add_argument("--out", default=str(ROOT / "models"))
args = parser.parse_args()
checkpoint, out = Path(args.checkpoint), Path(args.out)
saved = torch.load(checkpoint, map_location="cpu")
info = {"run": checkpoint.name.removesuffix("_best.pt"), "best_epoch": saved["epoch"]}

# Step 2: rebuild the network and load the weights (fails loudly if they do not fit)
if "model_name" in saved:                                      # a Part B checkpoint (train_seg.py)
    from models_seg import build_seg_model
    if saved["model_name"] != "unet_resnet34":
        raise SystemExit(f"The website draws the polyp outline with the U-Net ResNet34, not {saved['model_name']}")
    model = build_seg_model("unet_resnet34", pretrained=False)
    weights_file, info_file = "polyp_unet_resnet34.pt", "polyp_unet_resnet34.json"
else:                                                          # a Part A checkpoint (train_cnn.py)
    arch = saved.get("arch", "efficientnet")                   # the oldest runs have no 'arch': EfficientNet
    if arch not in ["efficientnet", "resnet50"]:
        raise SystemExit(f"The website uses EfficientNet-B0 and ResNet50, not {arch}")
    model = build_classifier(arch, len(saved["classes"]), saved["dropout"], pretrained=False)
    info = {"classes": saved["classes"], **info}
    weights_file, info_file = (("hyperkvasir_efficientnet_b0.pt", "classes.json") if arch == "efficientnet"
                               else ("hyperkvasir_resnet50.pt", "hyperkvasir_resnet50.json"))
model.load_state_dict(saved["model"])

# Step 3: save the weights only (no optimiser, no history) and where they came from
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / weights_file)
check_saved(out / weights_file)
(out / info_file).write_text(json.dumps(info, indent=2), encoding="utf-8")
print(f"Saved {weights_file} ({(out / weights_file).stat().st_size / 1e6:.1f} MB) and {info_file}: {info}")
