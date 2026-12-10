# Grad-CAM heatmaps for the Part A CNNs (EfficientNet-B0, ResNet50, small CNN): where in the image the model "looked" for its prediction.
# Uses a few correct and a few wrong test images per class (from evaluate.py's predictions)
# and saves two PNG grids: one for correct, one for wrong predictions.
# Run after evaluate.py:  python src/gradcam.py --dataset hyperkvasir --run <run name printed by train_cnn.py>
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from data import ROOT, SIZE, EndoscopyDataset, open_image, suffix
from models_cls import GRADCAM_MODELS, build_classifier, cam_layer



def gradcam_heatmap(model, image, target, device="cpu"):
    """Grad-CAM heatmap (same height x width as the image tensor, values 0-1) of the regions that raised
    the score of class 'target'. Hooks are added for this one call and removed again."""
    store = {}

    def save_output(module, inputs, output):
        store["activation"] = output                           # feature maps of the last conv block (e.g. 1280 x 7 x 7)
        output.register_hook(lambda grad: store.update(gradient=grad))   # their gradient, during backward()

    handle = cam_layer(model).register_forward_hook(save_output)
    try:
        with torch.enable_grad():                              # gradients are needed, even inside inference code
            model.zero_grad()
            x = image[None].to(device).requires_grad_(True)    # [None] adds the batch dimension; gradients also
            scores = model(x)                                  # flow when the network itself is frozen
            scores[0, target].backward()                       # gradient of this class score
    finally:
        handle.remove()                                        # never leave the hook on the model
    weights = store["gradient"].mean(dim=(2, 3), keepdim=True) # importance of each feature map
    cam = torch.relu((weights * store["activation"]).sum(dim=1, keepdim=True))    # weighted sum, keep positive
    cam = F.interpolate(cam, size=tuple(image.shape[-2:]), mode="bilinear")[0, 0] # e.g. 7x7 -> image size
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()   # scale to 0-1


if __name__ == "__main__":
    # Step 1: options
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
    parser.add_argument("--run", default="efficientnet")
    parser.add_argument("--per_class", type=int, default=3)   # images per class in each grid
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--mask_overlay", action="store_true") # model trained with the overlay masked
    args = parser.parse_args()
    name = f"{args.dataset}_{args.run}{suffix(args.mask_overlay)}"
    checkpoints, results = Path(args.checkpoints), Path(args.results)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 2: load the best model, the test set, and the saved test predictions
    saved = torch.load(checkpoints / f"{name}_best.pt", map_location=device)
    classes = saved["classes"]
    if saved.get("arch", "efficientnet") not in GRADCAM_MODELS:
        raise SystemExit(f"Grad-CAM is not available for {saved['arch']}: it has no convolution feature maps")
    model = build_classifier(saved.get("arch", "efficientnet"), len(classes), saved["dropout"], pretrained=False)   # old runs: EfficientNet
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    test_set = EndoscopyDataset(args.dataset, "test", classes, args.mask_overlay)
    predictions = pd.read_csv(results / f"{name}_test_predictions.csv", dtype={"id": str})

    # Step 3: one grid for correct and one for wrong predictions; rows = true classes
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
                heatmap = gradcam_heatmap(model, image, classes.index(item["pred"]), device)   # explain the predicted class
                original = open_image(test_set.rows.loc[i, "path"], args.mask_overlay).resize((SIZE, SIZE))   # as the model saw it
                ax.imshow(original)
                ax.imshow(heatmap, cmap="inferno", alpha=0.45)     # bright = important for the prediction
                ax.set_title(f"true: {cls}\npred: {item['pred']} ({item['prob_' + item['pred']]:.2f})", fontsize=9)
        fig.suptitle(f"{name}: Grad-CAM, {kind} test predictions", fontsize=13)
        fig.tight_layout()
        fig.savefig(results / f"{name}_gradcam_{kind}.png", dpi=120)
        plt.close(fig)
    print("Done. Grad-CAM grids saved in", results)
