# Test-set evaluation of one Part A model, run once after training.
# Writes: test predictions, per-class precision/recall/F1/ROC-AUC, summary (accuracy, macro-F1, MCC,
# ROC-AUC), confusion matrices (raw counts and row-normalised), loss/accuracy curves, parameter counts.
# Run:  python src/evaluate.py --dataset hyperkvasir --model efficientnet --run efficientnet
#       python src/evaluate.py --dataset hyperkvasir --model svm
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, matthews_corrcoef, roc_auc_score)
from data import ROOT, EndoscopyDataset, suffix
from models_cls import build_efficientnet, count_parameters
from svm_baseline import features_of

plt.rcParams.update({"font.size": 12})                         # large, readable text in every figure

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
parser.add_argument("--model", required=True, choices=["svm", "efficientnet"])
parser.add_argument("--run", default="efficientnet")           # run name used by train_cnn.py
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
parser.add_argument("--mask_overlay", action="store_true")     # test a model trained with the overlay masked
args = parser.parse_args()
name = (f"{args.dataset}_svm" if args.model == "svm" else f"{args.dataset}_{args.run}") + suffix(args.mask_overlay)
checkpoints, results = Path(args.checkpoints), Path(args.results)
results.mkdir(parents=True, exist_ok=True)

# Step 2: load the trained model and get its probabilities for every test image
if args.model == "svm":
    saved = joblib.load(checkpoints / f"{name}.joblib")
    classes = saved["classes"]
    test_set = EndoscopyDataset(args.dataset, "test", classes, args.mask_overlay)
    probs = saved["model"].predict_proba(features_of(test_set))
    svc = saved["model"][-1]                                   # the SVM inside the pipeline
    params = {"total_parameters": svc.support_vectors_.size + svc.dual_coef_.size + svc.intercept_.size,
              "trainable_parameters": svc.dual_coef_.size + svc.intercept_.size,
              "note": "SVM: stored support vectors + learned coefficients"}
else:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(checkpoints / f"{name}_best.pt", map_location=device)
    classes = saved["classes"]
    model = build_efficientnet(len(classes), saved["dropout"], pretrained=False)
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    test_set = EndoscopyDataset(args.dataset, "test", classes, args.mask_overlay)
    with torch.no_grad():
        batches = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in DataLoader(test_set, batch_size=64)]
    probs = torch.cat(batches).numpy()
    total, trainable = count_parameters(model)
    params = {"total_parameters": total, "trainable_parameters": trainable,
              "note": f"EfficientNet-B0, best epoch {saved['epoch']}"}
y_true = np.array(test_set.labels)
y_pred = probs.argmax(axis=1)                                  # predicted class = highest probability
labels = list(range(len(classes)))
print(f"{name}: {len(test_set)} test images")

# Step 3: save every test prediction with its probabilities
predictions = pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes])
predictions.insert(0, "pred", [classes[i] for i in y_pred])
predictions.insert(0, "true", [classes[i] for i in y_true])
predictions.insert(0, "id", test_set.rows["id"])
predictions.to_csv(results / f"{name}_test_predictions.csv", index=False)

# Step 4: per-class precision, recall, F1, support, and ROC-AUC (one class against the rest)
report = classification_report(y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0)
per_class = pd.DataFrame(report).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
per_class["roc_auc"] = [roc_auc_score(y_true == k, probs[:, k]) if 0 < (y_true == k).sum() < len(y_true) else np.nan
                        for k in labels]
per_class.round(3).to_csv(results / f"{name}_test_per_class.csv")
print(per_class.round(3).to_string())

# Step 5: summary numbers
try:
    auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
except ValueError as error:                                    # e.g. a class missing from the test set
    auc = np.nan
    print("Macro ROC-AUC not computed:", error)
summary = pd.DataFrame([{"model": name, "test_images": len(y_true), "accuracy": accuracy_score(y_true, y_pred),
                         "macro_f1": f1_score(y_true, y_pred, average="macro"),
                         "mcc": matthews_corrcoef(y_true, y_pred), "macro_roc_auc": auc}])
summary.round(4).to_csv(results / f"{name}_test_summary.csv", index=False)
print(summary.round(4).to_string(index=False))

# Step 6: confusion matrices: raw counts, and row-normalised (each row sums to 1 = recall per class)
for normalize, kind, fmt in [(None, "counts", "d"), ("true", "normalised", ".2f")]:
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    size = 3 + 1.1 * len(classes)                              # bigger figure for more classes
    fig, ax = plt.subplots(figsize=(size + 1, size))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=ax, cmap="Blues", values_format=fmt, xticks_rotation=45, colorbar=False)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")   # line labels up under their columns
    subtitle = "raw counts" if normalize is None else "row-normalised: each row = recall of that true class"
    ax.set_title(f"{name}, test set ({len(y_true)} images)\n{subtitle}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.tight_layout()
    fig.savefig(results / f"{name}_confusion_{kind}.png", dpi=150)
    plt.close(fig)

# Step 7: training curves (EfficientNet only; the SVM has no epochs)
history_file = results / f"{name}_history.csv"
if args.model == "efficientnet" and history_file.exists():
    history = pd.read_csv(history_file)
    for metric, label in [("loss", "Loss"), ("acc", "Accuracy")]:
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

# Step 8: parameter counts
pd.DataFrame([{"model": name, **params}]).to_csv(results / f"{name}_parameters.csv", index=False)
print("Done. Results saved in", results)
