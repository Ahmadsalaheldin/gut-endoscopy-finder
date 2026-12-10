# Test-set evaluation of one Part A model, run once after training.
# Writes: test predictions, per-class precision/recall/F1/ROC-AUC, summary (accuracy, macro-F1, MCC,
# ROC-AUC), confusion matrices (raw counts and row-normalised), parameter counts, and curves:
# loss/accuracy per epoch for the CNNs, validation macro-F1 per C for the two SVMs.
# Models: svm (colour + HOG), cnnsvm (CNN features + SVM), efficientnet, smallcnn, resnet50,
# convnext_linear, dinov2_linear.
# --bias_from_val: an extra report only. Learns one number per class on the VALIDATION set, added to that class's
# log-probability, to help classes the model almost never predicts. Writes only new files (*_val_bias.csv,
# *_bias_from_val.csv, *_confusion_normalised_with_val_bias.png): test scores without and with it. Nothing is
# ever fitted on the test set.
# Run:  python src/evaluate.py --dataset hyperkvasir --model efficientnet --run <run name printed by train_cnn.py>
#       python src/evaluate.py --dataset hyperkvasir --model svm
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, matthews_corrcoef, roc_auc_score)
from data import ROOT, EndoscopyDataset
from hparams import CNNSVM_RUN
from predict import ALL_MODELS, load_classifier

plt.rcParams.update({"font.size": 12})                         # large, readable text in every figure

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
parser.add_argument("--model", required=True, choices=ALL_MODELS)
parser.add_argument("--run", default="")                       # run name printed by train_cnn.py (CNNs only)
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
parser.add_argument("--mask_overlay", action="store_true")     # test a model trained with the overlay masked
parser.add_argument("--bias_from_val", action="store_true")    # extra report: per-class bias learned on val
args = parser.parse_args()
run = CNNSVM_RUN if args.model == "cnnsvm" else args.run   # the CNN-SVM has one fixed run name
checkpoints, results = Path(args.checkpoints), Path(args.results)
results.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

def save_confusion(y_true, y_pred, normalize, path, extra_title):
    """Confusion matrix figure: raw counts (normalize=None) or row-normalised (normalize='true')."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize=normalize)
    size = 3 + 1.1 * len(classes)                              # bigger figure for more classes
    fig, ax = plt.subplots(figsize=(size + 1, size))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=ax, cmap="Blues", values_format="d" if normalize is None else ".2f", xticks_rotation=45, colorbar=False)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")   # line labels up under their columns
    subtitle = "raw counts" if normalize is None else "row-normalised: each row = recall of that true class"
    ax.set_title(f"{name}, test set ({len(y_true)} images){extra_title}\n{subtitle}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fit_bias(log_probs, true, n_classes):
    """One bias per class, added to the log-probabilities, chosen for the best macro-F1 on THESE (validation)
    images. Simple search: for each class in turn try -3 to +3 in steps of 0.25, keep a value only if it
    helps; 3 rounds over all classes."""
    def macro_f1(bias):
        return f1_score(true, (log_probs + bias).argmax(axis=1), labels=list(range(n_classes)), average="macro",
                        zero_division=0)
    bias = np.zeros(n_classes)
    best = macro_f1(bias)
    for _ in range(3):
        for k in range(n_classes):
            for value in np.arange(-3, 3.01, 0.25):
                trial = bias.copy()
                trial[k] = value
                score = macro_f1(trial)
                if score > best + 1e-9:                        # keep it only if validation macro-F1 improves
                    best, bias = score, trial
    return bias


# Step 2: load the trained model and get its probabilities for every test image
name, classes, predict, params = load_classifier(args.dataset, args.model, run, checkpoints, args.mask_overlay, device)
test_set = EndoscopyDataset(args.dataset, "test", classes, args.mask_overlay)
probs, y_pred = predict(test_set)                              # probabilities and the chosen class (see predict.py)
y_true = np.array(test_set.labels)
labels = list(range(len(classes)))
print(f"{name}: {len(test_set)} test images")

if args.bias_from_val:
    # Extra report: learn the per-class bias on the VALIDATION set only, then score the test set without and
    # with it. Only new files are written, so the plain results above are never changed.
    val_set = EndoscopyDataset(args.dataset, "val", classes, args.mask_overlay)
    val_probs, val_pred = predict(val_set)
    val_true = np.array(val_set.labels)
    bias = fit_bias(np.log(val_probs + 1e-9), val_true, len(classes))
    pd.DataFrame({"class": classes, "bias": bias}).to_csv(results / f"{name}_val_bias.csv", index=False)
    biased_val = (np.log(val_probs + 1e-9) + bias).argmax(axis=1)
    biased_test = (np.log(probs + 1e-9) + bias).argmax(axis=1)
    rows = []
    for setting, val_choice, test_choice in [("without bias", val_pred, y_pred), ("with val bias", biased_val, biased_test)]:
        rows.append({"setting": setting,
                     "val_macro_f1": f1_score(val_true, val_choice, labels=labels, average="macro", zero_division=0),
                     "test_accuracy": accuracy_score(y_true, test_choice),
                     "test_macro_f1": f1_score(y_true, test_choice, labels=labels, average="macro", zero_division=0),
                     "test_mcc": matthews_corrcoef(y_true, test_choice),
                     "classes_never_predicted_on_test": len(set(labels) - set(test_choice.tolist()))})
    comparison = pd.DataFrame(rows).round(4)
    comparison.to_csv(results / f"{name}_bias_from_val.csv", index=False)
    save_confusion(y_true, biased_test, "true", results / f"{name}_confusion_normalised_with_val_bias.png",
                   " with per-class bias learned on val")
    print(pd.DataFrame({"class": classes, "bias": bias}).to_string(index=False))
    print(comparison.to_string(index=False))
    raise SystemExit(0)                                        # done: the plain outputs are made without this option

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
for normalize, kind in [(None, "counts"), ("true", "normalised")]:
    save_confusion(y_true, y_pred, normalize, results / f"{name}_confusion_{kind}.png", "")

# Step 7: training curves. CNNs: loss and accuracy per epoch. SVMs have no epochs: validation macro-F1 per C.
history_file, tuning_file = results / f"{name}_history.csv", results / f"{name}_tuning.csv"
if args.model in ["svm", "cnnsvm"] and tuning_file.exists():
    tuning = pd.read_csv(tuning_file)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tuning["C"], tuning["val_macro_f1"], color="#f47230", linewidth=2, marker="o", label="validation")
    ax.set_xscale("log")                                       # C values 0.1, 1, 10 equally spaced
    ax.set_xlabel("C (how strictly the SVM fits the training data)")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"{name}: validation macro-F1 per C")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(results / f"{name}_tuning_curve.png", dpi=150)
    plt.close(fig)
if args.model not in ["svm", "cnnsvm"] and history_file.exists():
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
