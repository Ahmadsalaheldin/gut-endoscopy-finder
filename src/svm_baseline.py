# Baseline: SVM on simple hand-made features (colour histogram + HOG shape features).
# Trained on train, C tuned on val. The test set is NOT used here (see evaluate.py).
# Run:  python src/svm_baseline.py --dataset hyperkvasir --checkpoints <folder> --results <folder>
# Research project only, not a diagnostic tool.

import argparse                                 # built-in: read options from the command line
from pathlib import Path
import joblib                                   # save and load the trained SVM
import numpy as np
import pandas as pd
from skimage.feature import hog                 # HOG: histogram of edge directions (shape features)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data import ROOT, EndoscopyDataset, open_image, suffix
from saving import check_saved


def image_features(path, mask_overlay=False):
    """One feature vector per image: 96 colour numbers + 1,764 HOG numbers."""
    image = open_image(path, mask_overlay).resize((128, 128))   # overlay masked first if asked
    pixels = np.array(image)
    # colour: for each of R, G, B, the share of pixels in 32 brightness bins
    colour = np.concatenate([np.histogram(pixels[..., c], bins=32, range=(0, 256))[0] for c in range(3)])
    colour = colour / (128 * 128)
    # shape: edge directions in 16x16-pixel cells of the grey image
    shape = hog(np.array(image.convert("L")), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([colour, shape])


def features_of(dataset_split):
    """Feature table (one row per image) for a whole split."""
    return np.stack([image_features(p, dataset_split.mask_overlay) for p in dataset_split.rows["path"]])


def make_svm(C, probability=False):
    """Scale every feature to mean 0 / std 1, then an RBF SVM; 'balanced' = class weights."""
    return make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", class_weight="balanced",
                                               probability=probability, random_state=42))


if __name__ == "__main__":
    # Step 1: options
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
    parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--mask_overlay", action="store_true")    # black out the HyperKvasir overlay box
    parser.add_argument("--run", default="svm")                    # file-name part; a new name keeps older files
    args = parser.parse_args()
    name = f"{args.dataset}_{args.run}{suffix(args.mask_overlay)}"  # e.g. hyperkvasir_svm_masked
    checkpoints, results = Path(args.checkpoints), Path(args.results)
    checkpoints.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    # Step 2: features for train and val
    train_set = EndoscopyDataset(args.dataset, "train", mask_overlay=args.mask_overlay)
    val_set = EndoscopyDataset(args.dataset, "val", train_set.classes, args.mask_overlay)
    print(f"Computing features: {len(train_set)} train, {len(val_set)} val images...")
    x_train, x_val = features_of(train_set), features_of(val_set)

    # Step 3: tune C (how strictly the SVM fits the training data) on the validation set
    rows = []
    for C in [0.1, 1, 10]:
        svm = make_svm(C).fit(x_train, train_set.labels)
        pred = svm.predict(x_val)
        rows.append({"C": C, "val_macro_f1": f1_score(val_set.labels, pred, average="macro"),
                     "val_accuracy": accuracy_score(val_set.labels, pred)})
        print(rows[-1])
    tuning = pd.DataFrame(rows)
    tuning.to_csv(results / f"{name}_tuning.csv", index=False)
    best_c = tuning.loc[tuning["val_macro_f1"].idxmax(), "C"]

    # Step 4: train the final SVM with the best C (with probabilities, needed for ROC-AUC) and save it
    final = make_svm(best_c, probability=True).fit(x_train, train_set.labels)
    joblib.dump({"model": final, "classes": train_set.classes}, checkpoints / f"{name}.joblib")
    check_saved(checkpoints / f"{name}.joblib")                # stops if Drive is full or the file was not saved
    print(f"Best C = {best_c}. SVM saved as {name}. Test it with evaluate.py --model svm --run {args.run}")
