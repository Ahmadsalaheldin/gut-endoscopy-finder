# Run every remaining GPU job in one go (notebook 05). Each job is skipped if its output already exists,
# so after a Colab disconnect the same command continues where it stopped. A failed job does not stop
# the others. At the end: a status table, every item "done" or "NOT DONE" with the reason
# (also saved as results/run_all_status.csv). Nothing is ever marked done without its output file.
# Order: earlier runs into the table; masked HyperKvasir; Part B; Kvasir-Capsule study + its winner;
# extra models (small CNN, ResNet50, CNN-SVM); cross-dataset tests.
# Run:  python src/run_all.py --checkpoints <folder> --results <folder>
#       python src/run_all.py --quick ...   (CPU smoke test only: 1 epoch; results are NOT for the report)
# Research project only, not a diagnostic tool.

import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
from hparams import (CNNSVM_RUN, STUDY_BASE, STUDY_BATCH, STUDY_CHANGES, STUDY_EPOCHS, STUDY_PATIENCE,
                     has_run, read_table, run_name, winner)
from models_cls import CNN_MODELS
from predict import file_name

SRC = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoints", required=True)
parser.add_argument("--results", required=True)
parser.add_argument("--quick", action="store_true")            # smoke test: every training run lasts 1 epoch
args = parser.parse_args()
CK, RES = Path(args.checkpoints), Path(args.results)
FOLDERS = ["--checkpoints", str(CK), "--results", str(RES)]
HK, KC = "hyperkvasir", "kvasir_capsule"

# Settings. EfficientNet base = the earlier runs; small CNN from scratch: higher learning rate, more epochs
# with early stop; ResNet50 (bigger, pretrained): lower learning rate.
BATCH = STUDY_BATCH                                    # 32, the same for every Part A CNN run
EPOCHS = {"efficientnet": 15, "smallcnn": 30, "resnet50": 15}
LR = {"efficientnet": 3e-4, "smallcnn": 1e-3, "resnet50": 1e-4}
PATIENCE = {"efficientnet": 0, "smallcnn": 5, "resnet50": 0}
SEG_MODELS, SEG_BATCH, SEG_EPOCHS = [("unet", 1e-3), ("unet_resnet34", 1e-4)], 16, 30
STUDY_EPOCHS_NOW = STUDY_EPOCHS
if args.quick:
    EPOCHS = {model: 1 for model in EPOCHS}
    SEG_EPOCHS = STUDY_EPOCHS_NOW = 1
STATUS = []


def run(command):
    """Run one src/ script, show its output live, and return (exit code, last line of output)."""
    full = [sys.executable, "-u", str(SRC / command[0])] + [str(part) for part in command[1:]]
    print("\n$ python src/" + " ".join(str(part) for part in command), flush=True)
    process = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=SRC.parent)
    last = ""
    for line in process.stdout:
        print(line, end="", flush=True)
        last = line.strip() or last
    return process.wait(), last


def note(item, reason=""):
    """Record one item: done (no reason) or NOT DONE (with the reason)."""
    STATUS.append({"item": item, "status": "NOT DONE" if reason else "done", "reason": reason})
    print(f"\n>>> {item}: {STATUS[-1]['status']} {reason}", flush=True)
    return not reason


def item(name, jobs):
    """jobs: (is_done, command) pairs, in order. A job runs only if it is not done yet; the item is done
    only when every job's check passes after it ran."""
    for is_done, command in jobs:
        if is_done():
            continue                                           # output already there: skip (resume)
        code, last = run(command)
        if code != 0:
            return note(name, f"{command[0]} failed (exit {code}): {last[:200]}")
        if not is_done():
            return note(name, f"{command[0]} finished but its output is missing")
    return note(name)


def result_exists(filename):
    return lambda: (RES / filename).exists()


def checkpoint_exists(filename):
    return lambda: (CK / filename).exists()


def trained(run_, dataset, mask=False):
    return lambda: has_run(RES, run_, dataset, mask)


def winner_tested(dataset, model, mask=False):
    """True if the validation winner of this group has its test numbers in the table."""
    def check():
        try:
            return pd.notna(winner(read_table(RES), dataset, mask, model)["test_macro_f1"])
        except ValueError:                                     # no run of this group yet
            return False
    return check


def train_cnn(dataset, model, aug, lr, wd, dropout, epochs, patience, mask=False):
    """Run name and command for one train_cnn.py run."""
    run_ = run_name(aug, lr, wd, dropout, BATCH, epochs, patience, model)
    command = ["train_cnn.py", "--dataset", dataset, "--model", model, "--aug", aug, "--lr", lr,
               "--weight_decay", wd, "--dropout", dropout, "--batch_size", BATCH, "--epochs", epochs,
               "--patience", patience] + (["--mask_overlay"] if mask else []) + FOLDERS
    return run_, command


def test_winner(dataset, model, mask=False):
    """Test the validation winner of one (dataset, model, mask) group ONCE: evaluate.py, Grad-CAM (CNNs),
    then its test numbers into the table."""
    label = f"{dataset}{' masked' if mask else ''} {model}: test the validation winner"
    try:
        best = winner(read_table(RES), dataset, mask, model)["run"]
    except ValueError:
        return note(label, "no finished training run to test")
    name, flag = file_name(dataset, model, best, mask), (["--mask_overlay"] if mask else [])
    jobs = [(result_exists(f"{name}_test_summary.csv"),
             ["evaluate.py", "--dataset", dataset, "--model", model, "--run", best] + flag + FOLDERS)]
    if model in CNN_MODELS:
        jobs.append((result_exists(f"{name}_gradcam_wrong.png"),
                     ["gradcam.py", "--dataset", dataset, "--run", best] + flag + FOLDERS))
    jobs.append((winner_tested(dataset, model, mask),
                 ["summarise_hparams.py", "--dataset", dataset, "--model", model, "--fill_test", "--results", RES] + flag))
    return item(f"{label} ({best})", jobs)


def seg_trained(run_):
    """Part B has no early stop: training is finished when the history has every epoch."""
    history = RES / f"{run_}_history.csv"
    return lambda: history.exists() and len(pd.read_csv(history)) >= SEG_EPOCHS


# 1. The two earlier EfficientNet runs as table rows, then the HyperKvasir one gets its test numbers
def backfilled():
    table = read_table(RES)
    hk = has_run(RES, "efficientnet_lr0.0003_bs32_do0.2", HK)
    kc = ((table["dataset"] == KC) & table["run"].astype(str).str.endswith("_split2")).any()
    return hk and kc
item("Earlier runs (HyperKvasir EfficientNet, Kvasir-Capsule _split2) into the table",
     [(backfilled, ["backfill_hparams.py", "--results", RES])])
test_winner(HK, "efficientnet")

# 2. Masked HyperKvasir: SVM and EfficientNet (base settings) with the overlay painted black
item("hyperkvasir masked svm: train and test",
     [(checkpoint_exists("hyperkvasir_svm_masked.joblib"), ["svm_baseline.py", "--dataset", HK, "--mask_overlay"] + FOLDERS),
      (result_exists("hyperkvasir_svm_masked_test_summary.csv"),
       ["evaluate.py", "--dataset", HK, "--model", "svm", "--mask_overlay"] + FOLDERS)])
masked_run, command = train_cnn(HK, "efficientnet", "light", LR["efficientnet"], 0.0, 0.2,
                                EPOCHS["efficientnet"], PATIENCE["efficientnet"], mask=True)
if item(f"hyperkvasir masked efficientnet: train ({masked_run})", [(trained(masked_run, HK, True), command)]):
    test_winner(HK, "efficientnet", mask=True)

# 3. Part B: both U-Nets, tested on the HyperKvasir test split and KvasirCapsule-SEG
for model, lr in SEG_MODELS:
    seg_run = f"seg_{model}_bce_dice_lr{lr}_bs{SEG_BATCH}_ep{SEG_EPOCHS}"   # the name train_seg.py builds
    item(f"Part B {model}: train and test ({seg_run})",
         [(seg_trained(seg_run), ["train_seg.py", "--model", model, "--loss", "bce+dice", "--lr", lr,
                                  "--batch_size", SEG_BATCH, "--epochs", SEG_EPOCHS] + FOLDERS),
          (result_exists(f"{seg_run}_test_summary.csv"), ["evaluate_seg.py", "--run", seg_run] + FOLDERS)])

# 4. Kvasir-Capsule EfficientNet study (one factor at a time); the winner is tested only when all runs are done
study_done = []
for change in STUDY_CHANGES:
    s = {**STUDY_BASE, **change}                               # the base setting with one option changed
    study_run, command = train_cnn(KC, "efficientnet", s["aug"], s["lr"], s["wd"], s["dropout"],
                                   STUDY_EPOCHS_NOW, STUDY_PATIENCE)
    study_done.append(item(f"kvasir_capsule study: train ({study_run})", [(trained(study_run, KC), command)]))
if all(study_done):
    test_winner(KC, "efficientnet")                            # among the study runs and the earlier _split2 run
else:
    note("kvasir_capsule efficientnet: test the validation winner",
         f"{study_done.count(False)} study run(s) not done; the winner is chosen only when all are done")

# 5. Extra models on both datasets: small CNN, ResNet50, CNN-SVM (each tested once)
for dataset in [HK, KC]:
    for model in ["smallcnn", "resnet50"]:
        extra_run, command = train_cnn(dataset, model, "light", LR[model], 0.0, 0.2, EPOCHS[model], PATIENCE[model])
        if item(f"{dataset} {model}: train ({extra_run})", [(trained(extra_run, dataset), command)]):
            test_winner(dataset, model)
    if item(f"{dataset} cnnsvm: train", [(trained(CNNSVM_RUN, dataset), ["cnn_svm.py", "--dataset", dataset] + FOLDERS)]):
        test_winner(dataset, "cnnsvm")

# 6. Cross-dataset tests: only for each model's final, tested validation winner (and the baseline SVM)
for dataset, other in [(HK, KC), (KC, HK)]:
    for model in ["efficientnet", "smallcnn", "resnet50", "cnnsvm", "svm"]:
        label = f"Cross-dataset: {dataset} {model} tested on {other}"
        if model == "svm":
            if not (CK / f"{dataset}_svm.joblib").exists():
                note(label, "baseline SVM not trained (notebook 03, cell 5)")
                continue
            best = ""
        else:
            if not winner_tested(dataset, model)():
                note(label, "this model's validation winner is not trained and tested yet")
                continue
            best = winner(read_table(RES), dataset, False, model)["run"]
        name = file_name(dataset, model, best)
        item(f"{label} ({name})", [(result_exists(f"cross_{name}_on_{other}_summary.csv"),
                                    ["cross_dataset.py", "--train_dataset", dataset, "--model", model, "--run", best]
                                    + FOLDERS)])

# 7. Status table: every item done or NOT DONE, with the reason
status = pd.DataFrame(STATUS)
status.to_csv(RES / "run_all_status.csv", index=False)
print("\n" + "=" * 100 + "\nSTATUS" + (" (QUICK SMOKE TEST: not for the report)" if args.quick else ""))
with pd.option_context("display.max_colwidth", 120, "display.width", 250):
    print(status.to_string(index=False))
print(f"\n{(status['status'] == 'done').sum()} done, {(status['status'] != 'done').sum()} NOT DONE")
