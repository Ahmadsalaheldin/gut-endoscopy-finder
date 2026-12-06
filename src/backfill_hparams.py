# Add the two EfficientNet runs made before the hyperparameter table existed as rows of
# results/hyperparameter_table.csv. Reads their existing result files and never changes them.
# Settings come from the run name; the old training script always used Adam without weight decay
# (the same as AdamW with weight decay 0), light augmentation and no early stop.
# Test columns stay empty: summarise_hparams.py --fill_test fills them for the validation winner only.
# Run:  python src/backfill_hparams.py --results <folder>
# Research project only, not a diagnostic tool.

import argparse
import re
from pathlib import Path
import pandas as pd
from hparams import read_table, save_run

OLD_RUNS = ["hyperkvasir_efficientnet_lr0.0003_bs32_do0.2",   # the website model (models/classes.json)
            "kvasir_capsule_efficientnet*_split2"]             # the Kvasir-Capsule run on the second split

parser = argparse.ArgumentParser()
parser.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
args = parser.parse_args()
results = Path(args.results)
problems = []
for pattern in OLD_RUNS:
    # Step 1: find exactly one run (its history file) for this pattern
    found = sorted(results.glob(f"{pattern}_history.csv"))
    if len(found) != 1:
        problems.append(f"{pattern}: expected 1 history file, found {[f.name for f in found]}")
        continue
    name = found[0].name.removesuffix("_history.csv")
    dataset = "hyperkvasir" if name.startswith("hyperkvasir_") else "kvasir_capsule"
    run = name.removeprefix(dataset + "_")

    # Step 2: numbers from the existing files (read only)
    history = pd.read_csv(found[0])
    best = history.loc[history["val_macro_f1"].idxmax()]       # the epoch train_cnn.py kept as *_best.pt
    params_file = results / f"{name}_parameters.csv"
    params = pd.read_csv(params_file)["total_parameters"].iloc[0] if params_file.exists() else None
    settings = re.search(r"lr([0-9.e-]+)_bs(\d+)_do([0-9.]+)", run)
    lr, batch, dropout = (float(settings[1]), int(settings[2]), float(settings[3])) if settings else (None,) * 3

    # Step 3: one row (updated, not duplicated, if it is already there)
    save_run(results, {"run": run, "model": "efficientnet", "dataset": dataset, "mask": False, "aug": "light",
                       "lr": lr, "weight_decay": 0.0, "dropout": dropout, "batch_size": batch,
                       "max_epochs": len(history), "patience": 0, "epochs_run": len(history),
                       "best_epoch": int(best["epoch"]), "best_val_macro_f1": round(best["val_macro_f1"], 4),
                       "parameters": params,
                       "note": "backfilled from existing result files; old script: Adam, no weight decay, "
                               "light augmentation, no early stop (so epochs run = epochs set)"})
    print(f"Backfilled {dataset} {run}: best epoch {int(best['epoch'])}, val macro-F1 {best['val_macro_f1']:.4f}")

print(read_table(results)[["run", "dataset", "best_val_macro_f1", "note"]].to_string(index=False))
if problems:
    raise SystemExit("NOT DONE: " + "; ".join(problems))
