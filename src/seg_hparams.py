# Part B hyperparameter study helpers: run names, the study settings, and the segmentation table
# (results/segmentation_hyperparameter_table.csv, one row per training run).
# As a script it adds rows for runs that already finished, from their existing files (read only):
#   python src/seg_hparams.py --add seg_unet_bce_dice_lr0.001_bs16_ep30 --results <folder>
# Research project only, not a diagnostic tool.

import argparse
import re
from pathlib import Path
import pandas as pd

SEG_TABLE = "segmentation_hyperparameter_table.csv"
TRAIN_COLUMNS = ["run", "model", "loss", "lr", "batch_size", "epochs", "epochs_run", "best_epoch",
                 "best_val_dice", "parameters", "note"]
TEST_SETS = ["hyperkvasir_test", "kvasircapsule_seg"]          # the test-set names evaluate_seg.py writes
# Test columns stay empty except for each model's validation winner (filled once by summarise_seg_hparams.py)
TEST_COLUMNS = [f"{test_set}_{metric}" for test_set in TEST_SETS for metric in ["dice", "iou", "precision", "recall"]]

# Study: one change at a time from each model's base setting. The unet and unet_resnet34 bases are the two
# earlier Part B runs; unet_resnet50 (added later) is trained with the ResNet34 base settings, then lr 3e-4.
SEG_BASE = {"unet": {"lr": 1e-3, "loss": "bce+dice", "batch_size": 16, "epochs": 30},
            "unet_resnet34": {"lr": 1e-4, "loss": "bce+dice", "batch_size": 16, "epochs": 30},
            "unet_resnet50": {"lr": 1e-4, "loss": "bce+dice", "batch_size": 16, "epochs": 30}}
SEG_CHANGES = {"unet": [{"lr": 3e-4}, {"epochs": 60}],
               "unet_resnet34": [{"lr": 3e-4}, {"lr": 5e-5}, {"loss": "bce"}, {"loss": "dice"}],
               "unet_resnet50": [{"lr": 3e-4}]}


def seg_run_name(model, loss, lr, batch_size, epochs):
    """Run name that holds every train_seg.py option, e.g. seg_unet_resnet34_bce_dice_lr0.0001_bs16_ep30."""
    return f"seg_{model}_{loss.replace('+', '_')}_lr{lr}_bs{batch_size}_ep{epochs}"


def read_seg_table(results):
    """The segmentation table, or an empty one with the right columns."""
    path = Path(results) / SEG_TABLE
    if not path.exists():
        return pd.DataFrame(columns=TRAIN_COLUMNS + TEST_COLUMNS)
    return pd.read_csv(path).reindex(columns=TRAIN_COLUMNS + TEST_COLUMNS)


def save_seg_run(results, row):
    """Add one run to the table; if the run is already there, update its training numbers (no duplicates)."""
    table = read_seg_table(results)
    same = table["run"] == row["run"]
    if same.any():
        for column, value in row.items():
            table.loc[same, column] = value
    else:
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.reindex(columns=TRAIN_COLUMNS + TEST_COLUMNS).to_csv(Path(results) / SEG_TABLE, index=False)


def seg_row(results, run, model, loss, lr, batch_size, epochs, parameters, note=""):
    """One table row: the settings, plus the best epoch and best validation Dice from the run's history file."""
    history = pd.read_csv(Path(results) / f"{run}_history.csv")
    best = history.loc[history["val_dice"].idxmax()]            # the epoch train_seg.py kept as *_best.pt
    return {"run": run, "model": model, "loss": loss, "lr": lr, "batch_size": batch_size, "epochs": epochs,
            "epochs_run": len(history), "best_epoch": int(best["epoch"]), "best_val_dice": round(best["val_dice"], 4),
            "parameters": parameters, "note": note}


def seg_winner(table, model):
    """The run of one model with the highest best validation Dice (test numbers are NOT used). Ties: first row."""
    group = table[table["model"] == model]
    if group.empty:
        raise ValueError(f"No {model} runs in {SEG_TABLE}")
    return group.loc[group["best_val_dice"].astype(float).idxmax()]


if __name__ == "__main__":
    # Add finished runs from their existing files; the settings are read from the run name
    parser = argparse.ArgumentParser()
    parser.add_argument("--add", action="append", required=True)   # run name; give --add once per run
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    from models_seg import build_seg_model                      # imported here: needs torch
    from models_cls import count_parameters
    for run in args.add:
        parts = re.fullmatch(r"seg_(unet_resnet34|unet_resnet50|unet)_(bce_dice|bce|dice)_lr(.+)_bs(\d+)_ep(\d+)", run)
        if parts is None:
            raise SystemExit(f"Not a train_seg.py run name: {run}")
        model, loss = parts[1], parts[2].replace("_", "+")
        epochs_run = len(pd.read_csv(Path(args.results) / f"{run}_history.csv"))
        if epochs_run < int(parts[5]):                          # Part B has no early stop: unfinished run
            raise SystemExit(f"{run} is not finished: {epochs_run} of {parts[5]} epochs")
        parameters = count_parameters(build_seg_model(model, pretrained=False))[0]   # the same network, counted
        row = seg_row(args.results, run, model, loss, float(parts[3]), int(parts[4]), int(parts[5]), parameters,
                      note="backfilled from existing result files")
        save_seg_run(args.results, row)
        print(f"Added {run}: best epoch {row['best_epoch']}, val Dice {row['best_val_dice']}")
