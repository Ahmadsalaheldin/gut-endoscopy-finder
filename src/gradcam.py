# Grad-CAM heatmaps for EfficientNet-B0: where in the image the model "looked" for its prediction.
# Uses a few correct and a few wrong test images per class (from evaluate.py's predictions)
# and saves two PNG grids: one for correct, one for wrong predictions.
# Run after evaluate.py:  python src/gradcam.py --dataset hyperkvasir --run efficientnet
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from data import ROOT, SIZE, EndoscopyDataset, open_image, suffix
from models_cls import build_efficientnet

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
parser.add_argument("--run", default="efficientnet")
parser.add_argument("--per_class", type=int, default=3)       # images per class in each grid
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
parser.add_argument("--mask_overlay", action="store_true")     # model trained with the overlay masked
args = parser.parse_args()
name = f"{args.dataset}_{args.run}{suffix(args.mask_overlay)}"
checkpoints, results = Path(args.checkpoints), Path(args.results)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Step 2: load the best model, the test set, and the saved test predictions
saved = torch.load(checkpoints / f"{name}_best.pt", map_location=device)
classes = saved["classes"]
model = build_efficientnet(len(classes), saved["dropout"], pretrained=False)
model.load_state_dict(saved["model"])
model.to(device).eval()
test_set = EndoscopyDataset(args.dataset, "test", classes, args.mask_overlay)
predictions = pd.read_csv(results / f"{name}_test_predictions.csv", dtype={"id": str})

# Step 3: catch the last convolution block's output and its gradient
store = {}


def save_output(module, inputs, output):
    store["activation"] = output                               # feature maps (1280 maps of 7x7)
    output.register_hook(lambda grad: store.update(gradient=grad))   # their gradient, during backward()


model.features[-1].register_forward_hook(save_output)


def gradcam(image, target):
    """Heatmap (SIZE x SIZE, values 0-1) of the image regions that raised the score of class 'target'."""
    model.zero_grad()
    scores = model(image[None].to(device))                     # [None] adds the batch dimension
    scores[0, target].backward()                               # gradient of this class score
    weights = store["gradient"].mean(dim=(2, 3), keepdim=True) # importance of each feature map
    cam = torch.relu((weights * store["activation"]).sum(dim=1, keepdim=True))   # weighted sum, keep positive
    cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear")[0, 0]          # 7x7 -> 224x224
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()   # scale to 0-1


# Step 4: one grid for correct and one for wrong predictions; rows = true classes
for correct in [True, False]:
    kind = "correct" if correct else "wrong"
    fig, axes = plt.subplots(len(classes), args.per_class, figsize=(3.2 * args.per_class, 3.4 * len(classes)),
                             squeeze=False)
    for row, cls in enumerate(classes):
        matches = predictions[(predictions["true"] == cls) & ((predictions["pred"] == cls) == correct)]
        chosen = matches.sample(frac=1, random_state=42).head(args.per_class)   # a few, picked at random
        for col in range(args.per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(chosen):
                continue                                       # not enough images of this kind
            item = chosen.iloc[col]
            i = test_set.rows.index[test_set.rows["id"] == item["id"]][0]   # position in the test set
            image, _ = test_set[i]
            heatmap = gradcam(image, classes.index(item["pred"]))   # explain the predicted class
            original = open_image(test_set.rows.loc[i, "path"], args.mask_overlay).resize((SIZE, SIZE))   # as the model saw it
            ax.imshow(original)
            ax.imshow(heatmap, cmap="inferno", alpha=0.45)     # bright = important for the prediction
            ax.set_title(f"true: {cls}\npred: {item['pred']} ({item['prob_' + item['pred']]:.2f})", fontsize=9)
    fig.suptitle(f"{name}: Grad-CAM, {kind} test predictions", fontsize=13)
    fig.tight_layout()
    fig.savefig(results / f"{name}_gradcam_{kind}.png", dpi=120)
    plt.close(fig)
print("Done. Grad-CAM grids saved in", results)
