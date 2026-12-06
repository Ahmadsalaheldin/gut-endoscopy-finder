# Hyperparameter study helpers for Part A: run names and the one results table.
# Plain Python and pandas only (no torch), so notebook 03 can import it too.
# Research project only, not a diagnostic tool.

from pathlib import Path
import pandas as pd

TABLE = "hyperparameter_table.csv"              # one row per training run, in the results folder
TRAIN_COLUMNS = ["run", "dataset", "mask", "aug", "lr", "weight_decay", "dropout", "batch_size",
                 "max_epochs", "patience", "epochs_run", "best_epoch", "best_val_macro_f1", "parameters"]
# Test columns stay empty for every run except the validation winner (filled once by summarise_hparams.py)
TEST_COLUMNS = ["test_accuracy", "test_macro_f1", "test_mcc", "test_macro_roc_auc"]


def run_name(aug, lr, weight_decay, dropout, batch_size, epochs, patience):
    """Run name that holds every training option, so two different runs never share files.
    Example: efficientnet_auglight_lr0.0003_wd0.0001_do0.2_bs32_ep15_pat0 (pat0 = no early stop)."""
    return (f"efficientnet_aug{aug}_lr{lr:g}_wd{weight_decay:g}_do{dropout:g}"
            f"_bs{batch_size}_ep{epochs}_pat{patience}")


def read_table(results):
    """The study table, or an empty table with the right columns if no run has finished yet."""
    path = Path(results) / TABLE
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=TRAIN_COLUMNS + TEST_COLUMNS)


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
    table[TRAIN_COLUMNS + TEST_COLUMNS].to_csv(Path(results) / TABLE, index=False)


def winner(table, dataset, mask=False):
    """The row with the highest best validation macro-F1 for one dataset (test numbers are NOT used).
    On a tie, the run listed first in the table wins."""
    group = table[(table["dataset"] == dataset) & (table["mask"] == mask)]
    if group.empty:
        raise ValueError(f"No runs for dataset={dataset}, mask={mask} in {TABLE}")
    return group.loc[group["best_val_macro_f1"].idxmax()]
