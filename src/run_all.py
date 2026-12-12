# Run every remaining GPU job in one go (notebook 05). Each job is skipped if its output already exists,
# so after a Colab disconnect the same command continues where it stopped. A failed job does not stop
# the others. At the end: a status table, every item "done" or "NOT DONE" with the reason
# (also saved as results/run_all_status.csv). Nothing is ever marked done without its output file.
# A training run counts as done only with its model file (*_best.pt or *.joblib, not empty). Exception: a run
# that will never be tested (not its group's validation winner, or already tested) keeps its row without it.
# A winner that is not tested yet and has no model file is trained again from epoch 1 (same row, no duplicate).
# Stops at the start if Drive has less than 2 GB free.
# Order: earlier runs into the table; masked HyperKvasir; Part B; Kvasir-Capsule study + its winner; Part B study;
# extra models (small CNN, ResNet50, CNN-SVM); Kvasir-Capsule study 2 (ResNet50 changes, ConvNeXt and DINOv2
# linear models); SVM baseline re-run; cross-dataset tests.
# Run:  python src/run_all.py --checkpoints <folder> --results <folder>
#       python src/run_all.py --quick ...   (CPU smoke test only: 1 epoch; results are NOT for the report)
# Research project only, not a diagnostic tool.

import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
from hparams import (CNNSVM_RUN, STUDY_BASE, STUDY_BATCH, STUDY_CHANGES, STUDY_EPOCHS, STUDY_PATIENCE, STUDY2,
                     STUDY2_BASE, STUDY2_CHANGES, has_run, read_table, run_name, winner)
from models_cls import GRADCAM_MODELS
from predict import file_name
from saving import free_gb, saved_ok
from seg_hparams import SEG_BASE, SEG_CHANGES, read_seg_table, seg_run_name, seg_winner

SRC = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoints", required=True)
parser.add_argument("--results", required=True)
parser.add_argument("--quick", action="store_true")            # smoke test: every training run lasts 1 epoch
parser.add_argument("--min_free_gb", type=float, default=2.0)  # stop at the start if Drive has less free space
args = parser.parse_args()
CK, RES = Path(args.checkpoints), Path(args.results)
CK.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
free = free_gb(CK)                                             # Drive can fill up during a long run: check first
print(f"Free space on Drive: {free:.1f} GB", flush=True)
if free < args.min_free_gb:
    raise SystemExit(f"STOPPED: only {free:.1f} GB free on Drive, at least {args.min_free_gb:g} GB needed. "
                     "Delete old files (and empty the Drive bin), then run again.")
FOLDERS = ["--checkpoints", str(CK), "--results", str(RES)]
HK, KC = "hyperkvasir", "kvasir_capsule"
# The SVM baseline re-run, scored with the SVM's own decision (earlier results used the highest probability).
# New file names (e.g. hyperkvasir_svm_owndecision_*), so the older SVM files are never changed.
SVM_RUN = "svm_owndecision"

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


def note(item, reason="", result=""):
    """Record one item: done (no reason) or NOT DONE (with the reason). result: numbers to show (optional)."""
    STATUS.append({"item": item, "status": "NOT DONE" if reason else "done", "reason": reason, "result": result})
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
    return lambda: saved_ok(CK / filename)                    # there and not empty


def model_file(dataset, model, run_, mask=False):
    """The file evaluate.py loads: <name>.joblib for the SVMs, <name>_best.pt for the networks."""
    name = file_name(dataset, model, run_, mask)
    return CK / (f"{name}.joblib" if model in ["svm", "cnnsvm"] else f"{name}_best.pt")


def tested(dataset, model, run_, mask=False):
    return (RES / f"{file_name(dataset, model, run_, mask)}_test_summary.csv").exists()


def trained(run_, dataset, model, mask=False, study=""):
    """Done if the run has its table row and its model file. Only validation winners are tested, so a run
    that is not the winner of its group (or is already tested) is done without the file. A winner without
    it is not done: the training job then starts it again from epoch 1 (train_cnn.py does that by itself
    when *_best.pt is missing) and replaces its table row."""
    def check():
        if not has_run(RES, run_, dataset, mask, study):
            return False
        if saved_ok(model_file(dataset, model, run_, mask)) or tested(dataset, model, run_, mask):
            return True
        return winner(read_table(RES), dataset, mask, model, study)["run"] != run_
    return check


def model_missing(label, path):
    """NOT DONE note for a test that cannot run because the model file is gone."""
    return note(label, f"the model file {path.name} is missing or empty (Drive full?). Free space on Drive and "
                       "run notebook 05 again: a validation winner without its file is trained again first")


def winner_tested(dataset, model, mask=False, study=""):
    """True if the validation winner of this group has its test numbers in the table."""
    def check():
        try:
            return pd.notna(winner(read_table(RES), dataset, mask, model, study)["test_macro_f1"])
        except ValueError:                                     # no run of this group yet
            return False
    return check


def train_cnn(dataset, model, aug, lr, wd, dropout, epochs, patience, mask=False, study="",
              max_frames=0, mixup=0.0, label_smoothing=0.0):
    """Run name and command for one train_cnn.py run. Options that are off are left out of the command."""
    run_ = run_name(aug, lr, wd, dropout, BATCH, epochs, patience, model, max_frames, mixup, label_smoothing)
    command = ["train_cnn.py", "--dataset", dataset, "--model", model, "--aug", aug, "--lr", lr,
               "--weight_decay", wd, "--dropout", dropout, "--batch_size", BATCH, "--epochs", epochs,
               "--patience", patience] + (["--mask_overlay"] if mask else []) + FOLDERS
    for flag, value in [("--study", study), ("--max_frames_per_video", max_frames), ("--mixup", mixup),
                        ("--label_smoothing", label_smoothing)]:
        if value:
            command += [flag, value]
    return run_, command


def test_winner(dataset, model, mask=False, study="", bias=False):
    """Test the validation winner of one (dataset, model, mask, study) group ONCE: evaluate.py, Grad-CAM (where
    it works), its test numbers into the table; with bias=True also the per-class bias report (learned on val)."""
    label = f"{dataset}{' masked' if mask else ''}{' ' + study if study else ''} {model}: test the validation winner"
    try:
        best = winner(read_table(RES), dataset, mask, model, study)["run"]
    except ValueError:
        return note(label, "no finished training run to test")
    name, flag = file_name(dataset, model, best, mask), (["--mask_overlay"] if mask else [])
    path = model_file(dataset, model, best, mask)
    evaluate = ["evaluate.py", "--dataset", dataset, "--model", model, "--run", best] + flag + FOLDERS
    jobs = [(result_exists(f"{name}_test_summary.csv"), evaluate)]
    if bias:
        jobs.append((result_exists(f"{name}_bias_from_val.csv"), evaluate + ["--bias_from_val"]))
    if model in GRADCAM_MODELS:
        jobs.append((result_exists(f"{name}_gradcam_wrong.png"),
                     ["gradcam.py", "--dataset", dataset, "--run", best] + flag + FOLDERS))
    jobs.append((winner_tested(dataset, model, mask, study),
                 ["summarise_hparams.py", "--dataset", dataset, "--model", model, "--study", study, "--fill_test",
                  "--results", RES] + flag))
    if not saved_ok(path) and not all(is_done() for is_done, _ in jobs):
        return model_missing(f"{label} ({best})", path)
    ok = item(f"{label} ({best})", jobs)
    if ok and bias:                                            # show the bias report next to the plain test score
        table = pd.read_csv(RES / f"{name}_bias_from_val.csv").set_index("setting")
        STATUS[-1]["result"] = (f"test macro-F1 without bias {table.loc['without bias', 'test_macro_f1']:.4f} | "
                                f"with val bias {table.loc['with val bias', 'test_macro_f1']:.4f}")
    return ok


def seg_model_ok(run_):
    """True if the run's model file is there and not empty, or if the run is already tested."""
    return saved_ok(CK / f"{run_}_best.pt") or (RES / f"{run_}_test_summary.csv").exists()


def seg_trained(run_):
    """Part B has no early stop: training is finished when the history has every epoch. Step 3 tests every
    run, so the model file is needed too (unless the run is already tested)."""
    history = RES / f"{run_}_history.csv"
    return lambda: history.exists() and len(pd.read_csv(history)) >= SEG_EPOCHS and seg_model_ok(run_)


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
def svm_scores(name):
    """Test macro-F1 and accuracy from one SVM test summary, or 'none' if there is no such file."""
    summary_file = RES / f"{name}_test_summary.csv"
    if not summary_file.exists():
        return "none"
    s = pd.read_csv(summary_file).iloc[0]
    return f"macro-F1 {s['macro_f1']:.4f}, accuracy {s['accuracy']:.4f}"


def svm_rerun(dataset, mask=False):
    """Train and test the SVM baseline under the new name, then put the old and new test scores side by side."""
    flag = ["--mask_overlay"] if mask else []
    old, new = file_name(dataset, "svm", "", mask), file_name(dataset, "svm", SVM_RUN, mask)
    label = f"{dataset}{' masked' if mask else ''} svm: re-run, scored by the SVM's own decision"
    item(label, [(checkpoint_exists(f"{new}.joblib"), ["svm_baseline.py", "--dataset", dataset, "--run", SVM_RUN] + flag + FOLDERS),
                 (result_exists(f"{new}_test_summary.csv"),
                  ["evaluate.py", "--dataset", dataset, "--model", "svm", "--run", SVM_RUN] + flag + FOLDERS)])
    done = (RES / f"{new}_test_summary.csv").exists()
    note(f"{dataset}{' masked' if mask else ''} svm: old vs new test scores",
         "" if done else "the re-run is not done",
         f"old {old}: {svm_scores(old)} | new {new} (own decision): {svm_scores(new)}")


svm_rerun(HK, mask=True)
masked_run, command = train_cnn(HK, "efficientnet", "light", LR["efficientnet"], 0.0, 0.2,
                                EPOCHS["efficientnet"], PATIENCE["efficientnet"], mask=True)
if item(f"hyperkvasir masked efficientnet: train ({masked_run})", [(trained(masked_run, HK, "efficientnet", True), command)]):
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
    study_done.append(item(f"kvasir_capsule study: train ({study_run})", [(trained(study_run, KC, "efficientnet"), command)]))
if all(study_done):
    test_winner(KC, "efficientnet")                            # among the study runs and the earlier _split2 run
else:
    note("kvasir_capsule efficientnet: test the validation winner",
         f"{study_done.count(False)} study run(s) not done; the winner is chosen only when all are done")

# 4b. Part B study, one change at a time per model; each model's winner (validation Dice) is tested once
def seg_epochs(epochs):
    return max(1, epochs // 30) if args.quick else epochs     # quick smoke test: 30 -> 1, 60 -> 2 epochs


def seg_in_table(run_, model):
    """Done if the run has its table row and, when it is its model's validation winner, its model file
    (the same rule as trained() for Part A)."""
    def check():
        table = read_seg_table(RES)
        if not (table["run"] == run_).any():
            return False
        return seg_model_ok(run_) or seg_winner(table, model)["run"] != run_
    return check


def seg_winner_tested(model):
    def check():
        try:
            return pd.notna(seg_winner(read_seg_table(RES), model)["hyperkvasir_test_dice"])
        except ValueError:
            return False
    return check


for model, base in SEG_BASE.items():
    base_run = seg_run_name(model, base["loss"], base["lr"], base["batch_size"], seg_epochs(base["epochs"]))
    if model in dict(SEG_MODELS):                              # unet, unet_resnet34: the earlier run (step 3)
        runs_ok = [item(f"Part B study {model}: earlier run into the table ({base_run})",
                        [(seg_in_table(base_run, model), ["seg_hparams.py", "--add", base_run, "--results", RES])])]
    else:                                                      # unet_resnet50: no earlier run, train the base
        runs_ok = [item(f"Part B study {model}: train ({base_run})",
                        [(seg_in_table(base_run, model),
                          ["train_seg.py", "--model", model, "--loss", base["loss"], "--lr", base["lr"],
                           "--batch_size", base["batch_size"], "--epochs", seg_epochs(base["epochs"])] + FOLDERS)])]
    for change in SEG_CHANGES[model]:
        s = {**base, **change}                                 # the base setting with one option changed
        seg_study_run = seg_run_name(model, s["loss"], s["lr"], s["batch_size"], seg_epochs(s["epochs"]))
        runs_ok.append(item(f"Part B study {model}: train ({seg_study_run})",
                            [(seg_in_table(seg_study_run, model),
                              ["train_seg.py", "--model", model, "--loss", s["loss"], "--lr", s["lr"],
                               "--batch_size", s["batch_size"], "--epochs", seg_epochs(s["epochs"])] + FOLDERS)]))
    if not all(runs_ok):
        note(f"Part B study {model}: test the validation winner",
             f"{runs_ok.count(False)} run(s) not done; the winner is chosen only when all are done")
        continue
    best = seg_winner(read_seg_table(RES), model)["run"]
    if not saved_ok(CK / f"{best}_best.pt") and not (RES / f"{best}_tta_comparison.csv").exists():
        model_missing(f"Part B study {model}: test the validation winner ({best})", CK / f"{best}_best.pt")
        continue
    if item(f"Part B study {model}: test the validation winner, plain and with flip averaging ({best})",
            [(result_exists(f"{best}_test_summary.csv"), ["evaluate_seg.py", "--run", best] + FOLDERS),
             (result_exists(f"{best}_tta_comparison.csv"), ["evaluate_seg.py", "--run", best, "--tta"] + FOLDERS),
             (seg_winner_tested(model), ["summarise_seg_hparams.py", "--model", model, "--fill_test", "--results", RES])]):
        tta = pd.read_csv(RES / f"{best}_tta_comparison.csv")  # plain and flip-averaged Dice side by side
        STATUS[-1]["result"] = " | ".join(f"{r.test_set} Dice plain {r.dice:.4f}, flip-averaged {r.tta_dice:.4f}"
                                          for r in tta.itertuples())

# 5. Extra models on both datasets: small CNN, ResNet50, CNN-SVM (each tested once)
for dataset in [HK, KC]:
    for model in ["smallcnn", "resnet50"]:
        extra_run, command = train_cnn(dataset, model, "light", LR[model], 0.0, 0.2, EPOCHS[model], PATIENCE[model])
        if item(f"{dataset} {model}: train ({extra_run})", [(trained(extra_run, dataset, model), command)]):
            test_winner(dataset, model)
    if item(f"{dataset} cnnsvm: train", [(trained(CNNSVM_RUN, dataset, "cnnsvm"), ["cnn_svm.py", "--dataset", dataset] + FOLDERS)]):
        test_winner(dataset, "cnnsvm")

# 5b. Kvasir-Capsule study 2: one change at a time on ResNet50 (base = the step 5 run, which gets a second row
# with study = kc_study2 from its finished files), then the two frozen-backbone linear models.
# Each model's winner (validation macro-F1, within study 2) is tested once, with the per-class bias report.
study2_ok = {}
for change in [{}] + STUDY2_CHANGES:
    s = {**STUDY2_BASE, **change}                              # the base setting with one option changed
    epochs = 1 if args.quick else s["epochs"]
    study2_run, command = train_cnn(KC, s["model"], s["aug"], s["lr"], s["wd"], s["dropout"], epochs, s["patience"],
                                    study=STUDY2, max_frames=s["max_frames"], mixup=s["mixup"],
                                    label_smoothing=s["label_smoothing"])
    label = "base, from step 5" if not change else "train"
    ok = item(f"kvasir_capsule study 2: {label} ({study2_run})", [(trained(study2_run, KC, s["model"], study=STUDY2), command)])
    study2_ok.setdefault(s["model"], []).append(ok)
for model, oks in study2_ok.items():
    if all(oks):
        test_winner(KC, model, study=STUDY2, bias=True)
    else:
        note(f"kvasir_capsule study 2 {model}: test the validation winner",
             f"{oks.count(False)} run(s) not done; the winner is chosen only when all are done")

# 5c. SVM baseline re-run on both datasets (needed for the cross-dataset SVM test)
for dataset in [HK, KC]:
    svm_rerun(dataset)

# 6. Cross-dataset tests: only for each model's final, tested validation winner (and the re-run SVM baseline)
for dataset, other in [(HK, KC), (KC, HK)]:
    for model in ["efficientnet", "smallcnn", "resnet50", "cnnsvm", "svm"]:
        label = f"Cross-dataset: {dataset} {model} tested on {other}"
        if model == "svm":
            if not saved_ok(CK / f"{file_name(dataset, 'svm', SVM_RUN)}.joblib"):
                note(label, "the SVM re-run (step 5c) is not done")
                continue
            best = SVM_RUN
        else:
            if not winner_tested(dataset, model)():
                note(label, "this model's validation winner is not trained and tested yet")
                continue
            best = winner(read_table(RES), dataset, False, model)["run"]
        name = file_name(dataset, model, best)
        if not saved_ok(model_file(dataset, model, best)) and not (RES / f"cross_{name}_on_{other}_summary.csv").exists():
            model_missing(f"{label} ({name})", model_file(dataset, model, best))
            continue
        item(f"{label} ({name})", [(result_exists(f"cross_{name}_on_{other}_summary.csv"),
                                    ["cross_dataset.py", "--train_dataset", dataset, "--model", model, "--run", best]
                                    + FOLDERS)])

# 7. Status table: every item done or NOT DONE, with the reason
status = pd.DataFrame(STATUS).fillna("")
status.to_csv(RES / "run_all_status.csv", index=False)
print("\n" + "=" * 100 + "\nSTATUS" + (" (QUICK SMOKE TEST: not for the report)" if args.quick else ""))
with pd.option_context("display.max_colwidth", 130, "display.width", 400):
    print(status.to_string(index=False))
print(f"\n{(status['status'] == 'done').sum()} done, {(status['status'] != 'done').sum()} NOT DONE")
