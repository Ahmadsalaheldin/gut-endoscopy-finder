# CNN-SVM hybrid for Part A: a CNN describes each image, an SVM decides the class.
# The CNN is EfficientNet-B0 with ImageNet weights, frozen (not trained on our data): its 1,280 pooled
# features per image go into the same SVM as the baseline (scaling + RBF kernel, class-balanced).
# C is tuned on val. The test set is NOT used here (see evaluate.py --model cnnsvm).
# Run:  python src/cnn_svm.py --dataset kvasir_capsule --checkpoints <folder> --results <folder>
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from data import ROOT, WORKERS, EndoscopyDataset, suffix
from hparams import CNNSVM_RUN, save_run
from models_cls import build_efficientnet, count_parameters
from saving import check_saved
from svm_baseline import make_svm


def feature_extractor(device, pretrained=True):
    """EfficientNet-B0 without its last layer: gives 1,280 numbers per image."""
    model = build_efficientnet(1, pretrained=pretrained)
    model.classifier = nn.Identity()                           # drop the class layer, keep the features
    return model.to(device).eval()


def cnn_features(dataset_split, extractor, device):
    """Feature table (one row per image) for a whole split. No augmentation: the images as the model sees them."""
    loader = DataLoader(dataset_split, batch_size=64, num_workers=WORKERS)
    with torch.no_grad():
        return np.concatenate([extractor(images.to(device)).cpu().numpy() for images, _ in loader])


def svm_parameters(svm):
    """Stored support vectors + learned coefficients of the SVM inside the pipeline."""
    svc = svm[-1]
    return svc.support_vectors_.size + svc.dual_coef_.size + svc.intercept_.size


if __name__ == "__main__":
    # Step 1: options
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--mask_overlay", action="store_true")    # black out the HyperKvasir overlay box
    args = parser.parse_args()
    name = f"{args.dataset}_{CNNSVM_RUN}{suffix(args.mask_overlay)}"
    checkpoints, results = Path(args.checkpoints), Path(args.results)
    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 2: CNN features for train and val (augment="none": the same image every time)
    train_set = EndoscopyDataset(args.dataset, "train", mask_overlay=args.mask_overlay, aug="none")
    val_set = EndoscopyDataset(args.dataset, "val", train_set.classes, args.mask_overlay)
    extractor = feature_extractor(device)
    print(f"{name}: CNN features for {len(train_set)} train, {len(val_set)} val images ({device})...")
    x_train, x_val = cnn_features(train_set, extractor, device), cnn_features(val_set, extractor, device)

    # Step 3: tune C on the validation set (same values as the baseline SVM)
    rows = []
    for C in [0.1, 1, 10]:
        svm = make_svm(C).fit(x_train, train_set.labels)
        pred = svm.predict(x_val)
        rows.append({"C": C, "val_macro_f1": f1_score(val_set.labels, pred, average="macro"),
                     "val_accuracy": accuracy_score(val_set.labels, pred)})
        print(rows[-1])
    tuning = pd.DataFrame(rows)
    tuning.to_csv(results / f"{name}_tuning.csv", index=False)
    best = tuning.loc[tuning["val_macro_f1"].idxmax()]

    # Step 4: final SVM with the best C (with probabilities, for ROC-AUC); save it and its table row
    final = make_svm(best["C"], probability=True).fit(x_train, train_set.labels)
    joblib.dump({"model": final, "classes": train_set.classes}, checkpoints / f"{name}.joblib")
    check_saved(checkpoints / f"{name}.joblib")                # stops if Drive is full or the file was not saved
    save_run(results, {"run": CNNSVM_RUN, "model": "cnnsvm", "dataset": args.dataset, "mask": args.mask_overlay,
                       "aug": "none", "best_val_macro_f1": round(best["val_macro_f1"], 4),
                       "parameters": count_parameters(extractor)[0] + svm_parameters(final),
                       "note": f"C={best['C']:g} chosen on val; frozen ImageNet EfficientNet-B0 features; "
                               "parameters = CNN + SVM support vectors and coefficients"})
    print(f"Done. Best C = {best['C']:g}, val macro-F1 {best['val_macro_f1']:.3f}. "
          f"Test it with evaluate.py --model cnnsvm --run {CNNSVM_RUN}")
