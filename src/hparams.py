# Hyperparameter study helpers for Part A: run names, the study settings, and the one results table.
# Plain Python and pandas only (no torch), so the notebooks can import it too.
# Research project only, not a diagnostic tool.

from pathlib import Path
import pandas as pd

TABLE = "hyperparameter_table.csv"              # one row per training run, in the results folder
TRAIN_COLUMNS = ["run", "model", "dataset", "mask", "aug", "lr", "weight_decay", "dropout", "batch_size",
                 "max_epochs", "patience", "epochs_run", "best_epoch", "best_val_macro_f1", "parameters", "note"]
# Test columns stay empty except for the validation winner of each (dataset, mask, model) group,
# filled once by summarise_hparams.py --fill_test
TEST_COLUMNS = ["test_accuracy", "test_macro_f1", "test_mcc", "test_macro_roc_auc"]

CNNSVM_RUN = "cnnsvm_effb0imagenet"             # CNN-SVM: frozen ImageNet EfficientNet-B0 features + SVM

# Kvasir-Capsule EfficientNet study: one factor at a time. Every run is the base setting with ONE option
# changed (6 runs instead of the full 2 x 3 x 2 x 2 = 24 grid). Used by notebooks 03 and 05.
STUDY_BASE = {"aug": "light", "wd": 0.0, "lr": 3e-4, "dropout": 0.2}
STUDY_CHANGES = [{}, {"aug": "strong"}, {"wd": 1e-4}, {"wd": 1e-2}, {"lr": 1e-4}, {"dropout": 0.5}]
STUDY_BATCH, STUDY_EPOCHS, STUDY_PATIENCE = 32, 15, 4   # the same for every study run


def run_name(aug, lr, weight_decay, dropout, batch_size, epochs, patience, model="efficientnet"):
    """Run name that holds every training option, so two different runs never share files.
    Example: efficientnet_auglight_lr0.0003_wd0.0001_do0.2_bs32_ep15_pat0 (pat0 = no early stop)."""
    return (f"{model}_aug{aug}_lr{lr:g}_wd{weight_decay:g}_do{dropout:g}"
            f"_bs{batch_size}_ep{epochs}_pat{patience}")


def read_table(results):
    """The study table, or an empty table with the right columns if no run has finished yet."""
    path = Path(results) / TABLE
    if not path.exists():
        return pd.DataFrame(columns=TRAIN_COLUMNS + TEST_COLUMNS)
    table = pd.read_csv(path).reindex(columns=TRAIN_COLUMNS + TEST_COLUMNS)   # adds columns missing in older tables
    table["model"] = table["model"].fillna(table["run"].str.split("_").str[0])   # the model is the run name's start
    return table


def save_run(results, row):
    """Add one finished run to the table. If the same run is already there (e.g. the cell was run
    again after a disconnect), its training numbers are updated instead, so no run is listed twice."""
    table = read_table(results)
    same = (table["run"] == row["run"]) & (table["dataset"] == row["dataset"]) & (table["mask"] == row["mask"])
    if same.any():
        for column, value in row.items():
            table.loc[same, column] = value
    else:
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.reindex(columns=TRAIN_COLUMNS + TEST_COLUMNS).to_csv(Path(results) / TABLE, index=False)


def has_run(results, run, dataset, mask=False):
    """True if this run has finished and has its row in the table."""
    table = read_table(results)
    return bool(((table["run"] == run) & (table["dataset"] == dataset) & (table["mask"] == mask)).any())


def winner(table, dataset, mask=False, model="efficientnet"):
    """The row with the highest best validation macro-F1 for one dataset and model (test numbers are NOT used).
    On a tie, the run listed first in the table wins."""
    group = table[(table["dataset"] == dataset) & (table["mask"] == mask) & (table["model"] == model)]
    if group.empty:
        raise ValueError(f"No {model} runs for dataset={dataset}, mask={mask} in {TABLE}")
    return group.loc[group["best_val_macro_f1"].astype(float).idxmax()]
