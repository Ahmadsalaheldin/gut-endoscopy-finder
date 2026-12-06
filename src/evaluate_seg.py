# Test-set evaluation of one Part B model, run once after training.
# Two test sets, reported separately: HyperKvasir test split, and KvasirCapsule-SEG (external, capsule camera).
# Writes: per-image and mean Dice / IoU / precision / recall, parameter counts, loss and Dice curves,
# and overlay figures (image, true mask, predicted mask) for the best, median and worst images.
# Metrics are computed on the 256 x 256 masks the model works with.
# Run:  python src/evaluate_seg.py --run seg_unet_resnet34_bce_dice_lr0.0001_bs16_ep30
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from data import ROOT, MEAN, STD
from data_seg import SegDataset
from models_cls import count_parameters
from models_seg import build_seg_model, seg_metrics

plt.rcParams.update({"font.size": 12})

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)                    # run name printed by train_seg.py
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
args = parser.parse_args()
name, checkpoints, results = args.run, Path(args.checkpoints), Path(args.results)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Step 2: load the best model (chosen on validation Dice)
saved = torch.load(checkpoints / f"{name}_best.pt", map_location=device)
model = build_seg_model(saved["model_name"], pretrained=False)
model.load_state_dict(saved["model"])
model.to(device).eval()
total, trainable = count_parameters(model)
pd.DataFrame([{"model": name, "total_parameters": total, "trainable_parameters": trainable,
               "note": f"best epoch {saved['epoch']}"}]).to_csv(results / f"{name}_parameters.csv", index=False)


def show(image):
    """Undo the normalisation so an image tensor can be drawn."""
    return (image.permute(1, 2, 0) * torch.tensor(STD) + torch.tensor(MEAN)).clamp(0, 1).numpy()


# Step 3: each test set: per-image metrics, means, and an overlay figure
summary = []
for test_name, dataset, split in [("hyperkvasir_test", "hyperkvasir", "test"),
                                  ("kvasircapsule_seg", "kvasir_capsule", "test-only")]:
    test_set = SegDataset(dataset, split)
    rows, preds = {"dice": [], "iou": [], "precision": [], "recall": []}, []
    with torch.no_grad():
        for images, masks in DataLoader(test_set, batch_size=16):
            logits = model(images.to(device)).cpu()
            for key, values in seg_metrics(logits, masks).items():
                rows[key] += values
            preds.append(logits > 0)                           # keep the 0/1 predictions for the figure
    per_image = pd.DataFrame({"id": test_set.rows["id"], **rows})
    per_image.round(4).to_csv(results / f"{name}_{test_name}_per_image.csv", index=False)
    means = per_image[list(rows)].mean()
    summary.append({"model": name, "test_set": test_name, "images": len(per_image), **means.round(4),
                    "median_dice": round(per_image["dice"].median(), 4)})
    print(summary[-1])

    # overlay figure: the 2 best, 2 median and 2 worst images by Dice; columns = image, true mask, predicted mask
    preds = torch.cat(preds)
    order = per_image["dice"].sort_values(ascending=False).index.tolist()
    middle = len(order) // 2
    picks = [("best", i) for i in order[:2]] + [("median", i) for i in order[middle - 1:middle + 1]] + \
            [("worst", i) for i in order[-2:]]
    fig, axes = plt.subplots(len(picks), 3, figsize=(10, 3.3 * len(picks)), squeeze=False)
    for row, (kind, i) in enumerate(picks):
        image, mask = test_set[i]
        panels = [(show(image), "image"), (mask[0], "true mask"), (preds[i, 0], "predicted mask")]
        for col, (picture, title) in enumerate(panels):
            axes[row, col].imshow(picture, cmap="gray" if col else None)
            axes[row, col].set_title(title if col else f"{kind}: Dice {per_image.loc[i, 'dice']:.2f}", fontsize=11)
            axes[row, col].axis("off")
    fig.suptitle(f"{name}\n{test_name}: best, median and worst test images", fontsize=13)
    fig.tight_layout()
    fig.savefig(results / f"{name}_{test_name}_overlays.png", dpi=120)
    plt.close(fig)
pd.DataFrame(summary).to_csv(results / f"{name}_test_summary.csv", index=False)

# Step 4: training curves: loss and Dice per epoch
history = pd.read_csv(results / f"{name}_history.csv")
for metric, label in [("loss", "Loss"), ("dice", "Dice")]:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(history["epoch"], history[f"train_{metric}"], color="#257de0", linewidth=2, marker="o", label="train")
    ax.plot(history["epoch"], history[f"val_{metric}"], color="#f47230", linewidth=2, marker="o", label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.set_title(f"{name}: {label.lower()} per epoch")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(results / f"{name}_{metric}_curve.png", dpi=150)
    plt.close(fig)
print("Done. Results saved in", results)
