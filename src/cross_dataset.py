# Cross-dataset test for Part A: a model trained on one dataset is tested on the OTHER dataset's images of the
# two classes both datasets have: polyp and pylorus. A prediction of any other class is wrong and shown as "other".
# Images: the other dataset's test and test-only images of those classes (never seen by this model).
# Writes predictions, per-class precision/recall/F1, a summary, and confusion matrices (counts, row-normalised).
# Run:  python src/cross_dataset.py --train_dataset hyperkvasir --model efficientnet --run <run>
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from data import ROOT, load_table, make_transform, open_image
from hparams import CNNSVM_RUN
from predict import ALL_MODELS, load_classifier

plt.rcParams.update({"font.size": 12})
SHARED = {"polyps": "polyp", "Polyp": "polyp", "pylorus": "pylorus", "Pylorus": "pylorus"}   # class name -> shared name
SHARED_CLASSES = ["polyp", "pylorus"]
COLUMNS = SHARED_CLASSES + ["other"]                           # predicted: a shared class, or anything else


class CrossImages(torch.utils.data.Dataset):
    """The other dataset's images of the shared classes, prepared exactly like validation images (no masking:
    Kvasir-Capsule has no overlay box, and a Kvasir-Capsule model never saw one)."""
    mask_overlay = False

    def __init__(self, rows):
        self.rows = rows.reset_index(drop=True)
        self.transform = make_transform(train=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.transform(open_image(self.rows.loc[i, "path"])), 0   # the label is not used here


def plot_confusion(matrix, fmt, title, path):
    """Rows = true shared class, columns = predicted (shared class or 'other')."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() if matrix.max() > 0 else 1)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            dark = matrix[r, c] > matrix.max() / 2
            ax.text(c, r, format(matrix[r, c], fmt), ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks(range(len(COLUMNS)), COLUMNS)
    ax.set_yticks(range(len(SHARED_CLASSES)), SHARED_CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # Step 1: options
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
    parser.add_argument("--model", required=True, choices=ALL_MODELS)
    parser.add_argument("--run", default="")                   # run name printed by train_cnn.py (CNNs only)
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    args = parser.parse_args()
    other = "kvasir_capsule" if args.train_dataset == "hyperkvasir" else "hyperkvasir"
    results = Path(args.results)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Step 2: the trained model, and the other dataset's test images of the shared classes
    run = CNNSVM_RUN if args.model == "cnnsvm" else args.run
    name, classes, predict, _ = load_classifier(args.train_dataset, args.model, run, args.checkpoints, device=device)
    out = f"cross_{name}_on_{other}"                           # e.g. cross_hyperkvasir_svm_on_kvasir_capsule
    rows = load_table(other)
    rows = rows[rows["split"].isin(["test", "test-only"]) & rows["class"].isin(SHARED)].copy()
    rows["true"] = rows["class"].map(SHARED)
    images = CrossImages(rows)
    known = [SHARED[c] for c in classes if c in SHARED]        # shared classes this model can predict at all
    print(f"{out}: {len(images)} images {rows['true'].value_counts().to_dict()}; the model knows {known}")

    # Step 3: predict; the model's own class name -> shared name, or "other"
    probs, chosen = predict(images)
    predicted = [classes[i] for i in chosen]
    rows["model_class"] = predicted
    rows["pred"] = [SHARED.get(c, "other") for c in predicted]
    rows["confidence"] = probs[np.arange(len(rows)), chosen].round(4)   # probability of the chosen class
    rows[["id", "split", "class", "true", "model_class", "pred", "confidence"]].to_csv(
        results / f"{out}_predictions.csv", index=False)

    # Step 4: precision, recall, F1 per shared class ("other" is always wrong), and a summary
    precision, recall, f1, support = precision_recall_fscore_support(
        rows["true"], rows["pred"], labels=SHARED_CLASSES, zero_division=0)
    per_class = pd.DataFrame({"precision": precision, "recall": recall, "f1": f1, "support": support,
                              "model_knows_class": [c in known for c in SHARED_CLASSES]}, index=SHARED_CLASSES)
    per_class.round(3).to_csv(results / f"{out}_per_class.csv")
    print(per_class.round(3).to_string())
    present = [c for c in SHARED_CLASSES if (rows["true"] == c).any()]
    summary = pd.DataFrame([{"model": name, "tested_on": other, "images": len(rows),
                             "accuracy": accuracy_score(rows["true"], rows["pred"]),
                             "macro_f1": f1_score(rows["true"], rows["pred"], labels=present, average="macro",
                                                  zero_division=0),
                             "share_predicted_other": (rows["pred"] == "other").mean(),
                             "model_knows": " + ".join(known) if known else "neither"}])
    summary.round(4).to_csv(results / f"{out}_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

    # Step 5: confusion matrices (rows: true polyp, pylorus; columns: polyp, pylorus, other)
    counts = confusion_matrix(rows["true"], rows["pred"], labels=COLUMNS)[:len(SHARED_CLASSES)]
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)   # each row sums to 1 = recall
    title = f"{name}\ntested on {other} ({len(rows)} images)"
    plot_confusion(counts, "d", title + ", raw counts", results / f"{out}_confusion_counts.png")
    plot_confusion(shares, ".2f", title + ", row-normalised", results / f"{out}_confusion_normalised.png")
    print("Done. Results saved in", results)
