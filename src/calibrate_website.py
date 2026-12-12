# Calibration for the website (notebook 06). Fitted on VALIDATION images only:
#   (a) one temperature per model: divides the scores before softmax, so the confidence matches how often
#       the model is right (temperature > 1 = less sure);
#   (b) the ensemble weight: website probability = w x EfficientNet-B0 + (1 - w) x ResNet50;
#   (c) an "unusual image" threshold on the top probability, with Kvasir-Capsule validation images and
#       random-noise images as the "not HyperKvasir" examples.
# Then the final website setup is tested ONCE on the HyperKvasir test set (accuracy, macro-F1, expected
# calibration error, accuracy per confidence band). A second test is refused.
# Every model sees each image twice (as it is and mirrored left-right) and the two scores are averaged,
# exactly as the website does. The website imports the small functions below, so both use the same maths.
# Writes: <out>/website_calibration.json, <results>/website_calibration_report.csv,
#         <results>/website_ensemble_test.csv
# Run:  python src/calibrate_website.py --checkpoints <folder> --results <folder> --out <folder>
# Research project only, not a diagnostic tool.

import numpy as np
import torch

TEMPERATURES = np.round(np.arange(0.5, 5.001, 0.05), 2)       # temperatures tried in (a)
WEIGHTS = np.round(np.arange(0.0, 1.001, 0.1), 1)              # EfficientNet weights tried in (b)
BANDS = [(0.0, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.0)]     # confidence bands for the test report


def model_logits(model, images):
    """Scores (logits) averaged over each image and its left-right mirror. images: N x 3 x H x W."""
    with torch.no_grad():
        return (model(images) + model(images.flip(3))) / 2


def softmax(logits, temperature=1.0):
    """Probabilities from scores (numpy, one row per image), after dividing by the temperature."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)                       # for numerical safety; does not change the result
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def combine(logits_list, temperatures, weights):
    """Ensemble probabilities: each model's temperature-scaled softmax, then a weighted average."""
    return sum(w * softmax(l, t) for l, t, w in zip(logits_list, temperatures, weights))


def nll(probs, labels):
    """Negative log-likelihood: low when the true class gets a high probability. Punishes sure-and-wrong."""
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12)))


def ece(probs, labels, bins=15):
    """Expected calibration error: average gap between confidence and accuracy, over 15 confidence bins
    (weighted by the number of images in each). 0 = confidence matches accuracy exactly."""
    confidence, right = probs.max(axis=1), probs.argmax(axis=1) == np.asarray(labels)
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(right[inside].mean() - confidence[inside].mean())
    return float(total)


def fit_temperature(logits, labels):
    """(a) The temperature with the lowest validation NLL (simple search over TEMPERATURES)."""
    return float(min(TEMPERATURES, key=lambda t: nll(softmax(logits, t), labels)))


def fit_threshold(in_scores, out_scores):
    """(c) Threshold on the top probability: below it = "unusual image". Chosen to separate the two groups
    best: the highest average of (share of HyperKvasir images kept, share of other images flagged)."""
    candidates = np.unique(np.concatenate([in_scores, out_scores]))
    def balanced(t):
        return ((in_scores >= t).mean() + (out_scores < t).mean()) / 2
    return float(max(candidates, key=balanced))


def main():
    import argparse
    import json
    from pathlib import Path
    import pandas as pd
    from PIL import Image
    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader
    from data import ROOT, WORKERS, EndoscopyDataset, make_transform
    from hparams import read_table, winner
    from models_cls import build_classifier
    from predict import file_name
    from saving import check_saved

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default=str(ROOT / "models"))     # where website_calibration.json goes
    parser.add_argument("--effnet_run", default="")                # default: the validation winner
    parser.add_argument("--resnet_run", default="")                # default: the validation winner
    parser.add_argument("--noise_images", type=int, default=200)
    args = parser.parse_args()
    checkpoints, results, out = Path(args.checkpoints), Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test_file = results / "website_ensemble_test.csv"
    if test_file.exists():                                         # the test set is used once only
        raise SystemExit(f"{test_file.name} already exists: the test set was already used. Nothing was changed.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hk = "hyperkvasir"

    # Step 1: the two models: each one's validation winner (main runs, overlay not masked)
    table = read_table(results)
    runs = {"efficientnet": args.effnet_run or winner(table, hk, False, "efficientnet")["run"],
            "resnet50": args.resnet_run or winner(table, hk, False, "resnet50")["run"]}
    models, classes = {}, None
    for arch, run in runs.items():
        saved = torch.load(checkpoints / f"{file_name(hk, arch, run)}_best.pt", map_location=device)
        if classes is not None and saved["classes"] != classes:
            raise SystemExit("The two models have different classes: they cannot be combined")
        classes = saved["classes"]
        model = build_classifier(arch, len(classes), saved["dropout"], pretrained=False)
        model.load_state_dict(saved["model"])
        models[arch] = model.to(device).eval()
        print(f"{arch}: {run}")

    # Step 2: scores for HyperKvasir validation, Kvasir-Capsule validation, random noise, HyperKvasir test
    class Noise(torch.utils.data.Dataset):
        """Random-colour pictures (fixed seed): clearly not endoscopy images."""
        def __init__(self, n):
            self.n, self.transform = n, make_transform(train=False)
        def __len__(self):
            return self.n
        def __getitem__(self, i):
            pixels = np.random.default_rng(i).integers(0, 256, (240, 280, 3), dtype=np.uint8)
            return self.transform(Image.fromarray(pixels)), 0

    def scores(dataset):
        """{model: logits (numpy)} and the labels, for every image of a dataset."""
        logits, labels = {arch: [] for arch in models}, []
        for images, targets in DataLoader(dataset, batch_size=32, num_workers=WORKERS):
            for arch, model in models.items():
                logits[arch].append(model_logits(model, images.to(device)).cpu().numpy())
            labels += targets.tolist()
        return {arch: np.concatenate(parts) for arch, parts in logits.items()}, np.array(labels)

    val, val_labels = scores(EndoscopyDataset(hk, "val", classes))
    kc_val, _ = scores(EndoscopyDataset("kvasir_capsule", "val"))      # labels not used: only "not HyperKvasir"
    noise, _ = scores(Noise(args.noise_images))
    print(f"Validation: {len(val_labels)} HyperKvasir, {len(kc_val['efficientnet'])} Kvasir-Capsule, "
          f"{args.noise_images} noise images")

    def describe(probs, labels):
        """Validation numbers for one setting."""
        pred = probs.argmax(axis=1)
        return {"val_nll": round(nll(probs, labels), 4), "val_ece": round(ece(probs, labels), 4),
                "val_accuracy": round(float((pred == labels).mean()), 4),
                "val_macro_f1": round(float(f1_score(labels, pred, average="macro")), 4)}

    # Step 3 (a): one temperature per model
    report, temperature = [], {}
    for arch in models:
        temperature[arch] = fit_temperature(val[arch], val_labels)
        for t, chosen in [(1.0, False), (temperature[arch], True)]:
            report.append({"part": "a. temperature", "model": arch, "setting": f"T = {t:g}", "chosen": chosen,
                           **describe(softmax(val[arch], t), val_labels)})

    # Step 3 (b): ensemble weight (lowest validation NLL, with the temperatures from (a))
    def ensemble(logits, w):
        return combine([logits["efficientnet"], logits["resnet50"]],
                       [temperature["efficientnet"], temperature["resnet50"]], [w, 1 - w])
    rows = [{"part": "b. ensemble weight", "model": "ensemble", "setting": f"EfficientNet {w:g}, ResNet50 {1 - w:g}",
             "weight": w, **describe(ensemble(val, w), val_labels)} for w in WEIGHTS]
    w_best = float(min(rows, key=lambda r: r["val_nll"])["weight"])
    for row in rows:
        row["chosen"] = row.pop("weight") == w_best
    report += rows

    # Step 3 (c): unusual-image threshold on the top probability of the calibrated ensemble
    top = {name: ensemble(logits, w_best).max(axis=1) for name, logits in
           [("hyperkvasir_val", val), ("kvasir_capsule_val", kc_val), ("noise", noise)]}
    threshold = fit_threshold(top["hyperkvasir_val"], np.concatenate([top["kvasir_capsule_val"], top["noise"]]))
    flagged = {name: round(float((s < threshold).mean()), 4) for name, s in top.items()}
    report.append({"part": "c. unusual-image threshold", "model": "ensemble", "setting": f"top probability < {threshold:.4f}",
                   "chosen": True, **{f"flagged_{name}": share for name, share in flagged.items()}})

    calibration = {
        "classes": classes,
        "tta": "average of the scores of the image and its left-right mirror",
        # run = the checkpoint's file name, as export_for_app.py records it (the website checks they match)
        "models": {arch: {"run": file_name(hk, arch, runs[arch]), "temperature": temperature[arch]} for arch in models},
        "ensemble_weights": {"efficientnet": w_best, "resnet50": round(1 - w_best, 1)},
        "ood": {"score": "top probability of the calibrated ensemble", "threshold": threshold,
                **{f"flagged_{name}": share for name, share in flagged.items()}},
        "fitted_on": "HyperKvasir validation images (temperatures, weights, threshold); Kvasir-Capsule validation "
                     "and random-noise images as the unusual examples (threshold). Never the test set."}
    (out / "website_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    check_saved(out / "website_calibration.json")
    pd.DataFrame(report).to_csv(results / "website_calibration_report.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))

    # Step 4: the HyperKvasir TEST set, once: the calibrated ensemble, and the same ensemble without temperatures
    test, test_labels = scores(EndoscopyDataset(hk, "test", classes))
    plain = combine([test["efficientnet"], test["resnet50"]], [1.0, 1.0], [w_best, 1 - w_best])
    rows = []
    for setting, probs in [("calibrated ensemble", ensemble(test, w_best)), ("ensemble without temperatures", plain)]:
        pred, confidence = probs.argmax(axis=1), probs.max(axis=1)
        right = pred == test_labels
        rows.append({"setting": setting, "band": "all", "images": len(test_labels),
                     "accuracy": round(float(right.mean()), 4), "mean_confidence": round(float(confidence.mean()), 4),
                     "macro_f1": round(float(f1_score(test_labels, pred, average="macro")), 4),
                     "ece": round(ece(probs, test_labels), 4),
                     "flagged_unusual": round(float((confidence < threshold).mean()), 4) if setting.startswith("cal") else None})
        for low, high in BANDS:                                # accuracy per confidence band
            inside = (confidence >= low) & ((confidence < high) if high < 1 else (confidence <= high))
            rows.append({"setting": setting, "band": f"{low:.0%}-{high:.0%}", "images": int(inside.sum()),
                         "accuracy": round(float(right[inside].mean()), 4) if inside.any() else None,
                         "mean_confidence": round(float(confidence[inside].mean()), 4) if inside.any() else None})
    pd.DataFrame(rows).to_csv(test_file, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved {out / 'website_calibration.json'}, website_calibration_report.csv and {test_file.name}")


if __name__ == "__main__":
    main()
