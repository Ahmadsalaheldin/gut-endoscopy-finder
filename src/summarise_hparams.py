# Print the Part A hyperparameter table as markdown, and the winner of each (dataset, mask, model) group,
# chosen by validation macro-F1. The test set plays no part in choosing. With --fill_test, the winner's test
# numbers (from its *_test_summary.csv, written by evaluate.py) are copied into its row: the test set is used once.
# Run:  python src/summarise_hparams.py
#       python src/summarise_hparams.py --dataset kvasir_capsule --model efficientnet --fill_test
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import pandas as pd
from hparams import TABLE, TEST_COLUMNS, read_table, winner

parser = argparse.ArgumentParser()
parser.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
parser.add_argument("--dataset", choices=["hyperkvasir", "kvasir_capsule"])   # needed for --fill_test
parser.add_argument("--model", default="efficientnet",
                    choices=["efficientnet", "smallcnn", "resnet50", "convnext_linear", "dinov2_linear", "cnnsvm"])
parser.add_argument("--study", default="")                     # "" = main runs; e.g. kc_study2
parser.add_argument("--mask_overlay", action="store_true")     # pick the winner among masked runs
parser.add_argument("--fill_test", action="store_true")        # copy the winner's test numbers into the table
args = parser.parse_args()
results = Path(args.results)
table = read_table(results)
if table.empty:
    raise SystemExit(f"No runs in {results / TABLE} yet: run train_cnn.py first")

# Step 1: copy the winner's test numbers into the table (once, winner only)
if args.fill_test:
    if args.dataset is None:
        raise SystemExit("--fill_test needs --dataset")
    best = winner(table, args.dataset, args.mask_overlay, args.model, args.study)
    group = ((table["dataset"] == args.dataset) & (table["mask"] == args.mask_overlay) & (table["model"] == args.model)
             & (table["study"] == args.study))
    tested = table[group & table["test_macro_f1"].notna()]
    if (tested.index != best.name).any():                      # another run already has test numbers: refuse
        raise SystemExit(f"STOP: test numbers already filled for another run: {list(tested['run'])}")
    summary_file = results / f"{args.dataset}_{best['run']}{'_masked' if args.mask_overlay else ''}_test_summary.csv"
    if not summary_file.exists():
        raise SystemExit(f"Missing {summary_file.name}: run evaluate.py --model {args.model} --run {best['run']} first")
    summary = pd.read_csv(summary_file).iloc[0]
    for column in TEST_COLUMNS:                                # test_accuracy <- accuracy, and so on
        table.loc[best.name, column] = summary[column.removeprefix("test_")]
    table.to_csv(results / TABLE, index=False)
    print(f"Test numbers saved for the winner only: {best['run']}\n")

# Step 2: print every run as a markdown table, best validation macro-F1 first
shown = table.sort_values(["dataset", "study", "mask", "model", "best_val_macro_f1"],
                          ascending=[True, True, True, True, False])
cells = shown.astype(object).where(shown.notna(), "")     # empty cells print as blank
print("| " + " | ".join(shown.columns) + " |")
print("|" + "---|" * len(shown.columns))
for row in cells.itertuples(index=False):
    print("| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) + " |")

# Step 3: the winner of each group, chosen on validation only
print("\nWinners (highest best validation macro-F1; test numbers are not used to choose):")
for (dataset, study, mask, model), _ in shown.groupby(["dataset", "study", "mask", "model"]):
    best = winner(table, dataset, mask, model, study)
    test = "not tested yet" if pd.isna(best["test_macro_f1"]) else f"test macro-F1 {best['test_macro_f1']:.4f}"
    print(f"- {dataset}{' (masked)' if mask else ''}{', ' + study if study else ''}, {model}: {best['run']}, "
          f"val macro-F1 {best['best_val_macro_f1']:.4f}, {test}")
