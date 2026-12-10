# Print the Part B segmentation table as markdown, and each model's winner, chosen by validation Dice only.
# With --fill_test, the winner's test numbers (from its *_test_summary.csv, written by evaluate_seg.py) are
# copied into its row: each model's test numbers are filled once, for its validation winner only.
# Run:  python src/summarise_seg_hparams.py --results <folder>
#       python src/summarise_seg_hparams.py --model unet --fill_test --results <folder>   (after evaluate_seg.py)
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import pandas as pd
from seg_hparams import SEG_TABLE, TEST_COLUMNS, read_seg_table, seg_winner

parser = argparse.ArgumentParser()
parser.add_argument("--results", default=str(Path(__file__).resolve().parent.parent / "results"))
parser.add_argument("--model", choices=["unet", "unet_resnet34", "unet_resnet50"])   # needed for --fill_test
parser.add_argument("--fill_test", action="store_true")
args = parser.parse_args()
results = Path(args.results)
table = read_seg_table(results)
if table.empty:
    raise SystemExit(f"No runs in {results / SEG_TABLE} yet")

# Step 1: copy the winner's test numbers into the table (once, winner only)
if args.fill_test:
    if args.model is None:
        raise SystemExit("--fill_test needs --model")
    best = seg_winner(table, args.model)
    tested = table[(table["model"] == args.model) & table[TEST_COLUMNS[0]].notna()]
    if (tested.index != best.name).any():                      # another run already has test numbers: refuse
        raise SystemExit(f"STOP: test numbers already filled for another run: {list(tested['run'])}")
    summary_file = results / f"{best['run']}_test_summary.csv"
    if not summary_file.exists():
        raise SystemExit(f"Missing {summary_file.name}: run evaluate_seg.py --run {best['run']} first")
    summary = pd.read_csv(summary_file).set_index("test_set")
    for column in TEST_COLUMNS:                                # e.g. hyperkvasir_test_dice <- row hyperkvasir_test, dice
        test_set, metric = column.rsplit("_", 1)
        table.loc[best.name, column] = summary.loc[test_set, metric]
    table.to_csv(results / SEG_TABLE, index=False)
    print(f"Test numbers saved for the winner only: {best['run']}\n")

# Step 2: every run as a markdown table, best validation Dice first
shown = table.sort_values(["model", "best_val_dice"], ascending=[True, False])
cells = shown.astype(object).where(shown.notna(), "")
print("| " + " | ".join(shown.columns) + " |")
print("|" + "---|" * len(shown.columns))
for row in cells.itertuples(index=False):
    print("| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) + " |")

# Step 3: the winner of each model, chosen on validation Dice only
print("\nWinners (highest best validation Dice; test numbers are not used to choose):")
for model in sorted(table["model"].unique()):
    best = seg_winner(table, model)
    test = ("not tested yet" if pd.isna(best["hyperkvasir_test_dice"]) else
            f"test Dice HyperKvasir {best['hyperkvasir_test_dice']:.4f}, KvasirCapsule-SEG {best['kvasircapsule_seg_dice']:.4f}")
    print(f"- {model}: {best['run']}, val Dice {best['best_val_dice']:.4f} at epoch {best['best_epoch']}, {test}")
