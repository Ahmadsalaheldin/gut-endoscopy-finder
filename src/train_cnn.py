# Train a Part A network: EfficientNet-B0 or ResNet50 (fine-tuned from ImageNet), a small CNN from scratch,
# or a linear layer on a frozen ConvNeXt-Tiny / DINOv2-small (only the new layer learns).
# Extra options (off by default): at most N frames per video per epoch, mixup, label smoothing.
# Class-weighted cross-entropy, AdamW. Saves a checkpoint every epoch and resumes from it
# (Colab disconnects). The best epoch (highest val macro-F1) is kept for evaluate.py (*_best.pt). Every save is
# checked (a full Drive stops the run). When the run is finished, the resume file (*_last.pt) is deleted.
# Every option is part of the run name, so no run overwrites another. After the run, one row is
# added to results/hyperparameter_table.csv. The test set is NOT used here.
# Run:  python src/train_cnn.py --dataset kvasir_capsule --aug light --lr 3e-4 --weight_decay 1e-4 --dropout 0.2
# Research project only, not a diagnostic tool.

import argparse                                 # built-in: read options from the command line
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import numpy as np
from data import ROOT, WORKERS, EndoscopyDataset, FramesPerVideoSampler, class_weights, suffix
from models_cls import CNN_MODELS, build_classifier, count_parameters
from hparams import run_name, save_run
from saving import check_saved, save_checked, saved_ok

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
parser.add_argument("--model", default="efficientnet", choices=CNN_MODELS)
parser.add_argument("--aug", default="light", choices=["none", "light", "strong", "colour"])   # training augmentation
parser.add_argument("--lr", type=float, default=3e-4)          # learning rate: size of each update step
parser.add_argument("--weight_decay", type=float, default=0.0) # pulls weights towards 0 each step (against overfitting)
parser.add_argument("--batch_size", type=int, default=32)      # images per update step
parser.add_argument("--epochs", type=int, default=15)          # most passes over the training set
parser.add_argument("--dropout", type=float, default=0.2)      # share of features switched off during training
parser.add_argument("--patience", type=int, default=0)         # stop after this many epochs without a better
                                                               # val macro-F1; 0 = off (always run all epochs)
parser.add_argument("--max_frames_per_video", type=int, default=0)   # each epoch, at most N random frames from
                                                               # every training video; 0 = off (Kvasir-Capsule only)
parser.add_argument("--mixup", type=float, default=0.0)        # mix pairs of images and their labels; 0 = off
parser.add_argument("--label_smoothing", type=float, default=0.0)   # target = 1 - X for the true class; 0 = off
parser.add_argument("--study", default="")                     # study label for the table row (not in the run name)
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
parser.add_argument("--mask_overlay", action="store_true")     # black out the HyperKvasir overlay box
args = parser.parse_args()
if args.max_frames_per_video and args.dataset != "kvasir_capsule":
    raise SystemExit("--max_frames_per_video is for Kvasir-Capsule (HyperKvasir file names have no video ID)")
run = run_name(args.aug, args.lr, args.weight_decay, args.dropout, args.batch_size, args.epochs, args.patience,
               args.model, args.max_frames_per_video, args.mixup, args.label_smoothing)
name = f"{args.dataset}_{run}{suffix(args.mask_overlay)}"     # masked runs end in _masked
checkpoints, results = Path(args.checkpoints), Path(args.results)
checkpoints.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)                                          # same random start every time
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device, "| run:", name)

# Step 2: data (only the training images are augmented)
train_set = EndoscopyDataset(args.dataset, "train", mask_overlay=args.mask_overlay, aug=args.aug)
val_set = EndoscopyDataset(args.dataset, "val", train_set.classes, args.mask_overlay)
sampler = FramesPerVideoSampler(train_set, args.max_frames_per_video) if args.max_frames_per_video else None
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                          num_workers=WORKERS, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=WORKERS, pin_memory=True)
print(f"Classes: {train_set.classes}\nTrain {len(train_set)}, val {len(val_set)} images"
      + (f" ({len(sampler)} training images per epoch)" if sampler else ""))

# Step 3: model, class-weighted loss, optimiser
# AdamW = Adam with weight decay done the right way; with weight_decay=0 it is exactly Adam.
# Class weights come from the full training set (also when frames per video are capped).
try:
    model = build_classifier(args.model, len(train_set.classes), args.dropout).to(device)
except Exception as error:                                     # e.g. DINOv2 weights cannot be downloaded
    raise SystemExit(f"SKIPPED: the pretrained weights for {args.model} could not be loaded: {error}")
weights = class_weights(train_set).to(device)
train_loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)   # used for learning
loss_fn = nn.CrossEntropyLoss(weight=weights)                  # plain loss, reported for train and val
trainable = [p for p in model.parameters() if p.requires_grad] # frozen backbones: only the head
optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
rng = np.random.default_rng(42)                                # mixup's random mixing amounts


def run_epoch(loader, train):
    """One pass over a loader. Updates the model only if train=True. Returns loss, accuracy, macro-F1."""
    model.train(train)                                         # train mode: dropout on; eval mode: off
    total_loss, labels, preds = 0.0, [], []
    with torch.set_grad_enabled(train):                        # gradients only needed for training
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            if train and args.mixup:
                # mixup: blend each image with another one from the batch; the loss is blended the same way
                share = float(rng.beta(args.mixup, args.mixup))        # how much of the first image (0 to 1)
                other = torch.randperm(len(images), device=device)
                scores = model(share * images + (1 - share) * images[other])
                loss = share * train_loss_fn(scores, targets) + (1 - share) * train_loss_fn(scores, targets[other])
            else:
                scores = model(images)
                loss = (train_loss_fn if train else loss_fn)(scores, targets)
            if train:
                optimizer.zero_grad()                          # clear old gradients
                loss.backward()                                # compute new gradients
                optimizer.step()                               # update the weights
            total_loss += loss.item() * len(targets)
            labels += targets.tolist()
            preds += scores.argmax(dim=1).tolist()
    accuracy = sum(l == p for l, p in zip(labels, preds)) / len(labels)
    return total_loss / len(labels), accuracy, float(f1_score(labels, preds, average="macro"))


def best_epoch(history):
    """Epoch number (1, 2, ...) with the highest validation macro-F1 so far; 0 if no epoch yet."""
    if not history:
        return 0
    return max(history, key=lambda h: h["val_macro_f1"])["epoch"]


def finished(history):
    """True if a run with this history needs no more epochs (all epochs done, or early stop reached)."""
    return len(history) >= args.epochs or bool(args.patience and len(history) - best_epoch(history) >= args.patience)


# Step 4: resume, or see that the run is already finished, or start from epoch 1.
# A run counts only if its best model (*_best.pt) is on disk; without it, training starts again from epoch 1.
last_path, best_path = checkpoints / f"{name}_last.pt", checkpoints / f"{name}_best.pt"
history_path = results / f"{name}_history.csv"
start, history, best_f1 = 0, [], -1.0
if last_path.exists() and saved_ok(best_path):                 # unfinished run: continue after its last epoch
    state = torch.load(last_path, map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start, history, best_f1 = state["epoch"] + 1, state["history"], state["best_f1"]
    print(f"Resuming after epoch {start}")
elif saved_ok(best_path) and history_path.exists() and finished(pd.read_csv(history_path).to_dict("records")):
    history = pd.read_csv(history_path).to_dict("records")     # finished earlier (its resume file was deleted)
    start, best_f1 = args.epochs, max(h["val_macro_f1"] for h in history)
    print("Already finished: nothing to train")
elif history_path.exists():
    print("Starting again from epoch 1: the best model file (*_best.pt) or the resume file is missing")

# Step 5: train; after every epoch save the history, the best model and a checkpoint
for epoch in range(start, args.epochs):
    if sampler:
        sampler.set_epoch(epoch)                               # a new random choice of frames every epoch
    # early stop: checked before each epoch, so it also works after a resume
    if args.patience and len(history) - best_epoch(history) >= args.patience:
        print(f"Early stop: no better val macro-F1 for {args.patience} epochs (best epoch {best_epoch(history)})")
        break
    train_loss, train_acc, train_f1 = run_epoch(train_loader, train=True)
    val_loss, val_acc, val_f1 = run_epoch(val_loader, train=False)
    history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "train_macro_f1": train_f1,
                    "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1})
    print(f"Epoch {epoch + 1}/{args.epochs}: train loss {train_loss:.3f} acc {train_acc:.3f} | "
          f"val loss {val_loss:.3f} acc {val_acc:.3f} macro-F1 {val_f1:.3f}")
    if val_f1 > best_f1:                                       # best so far on validation: keep it
        best_f1 = val_f1
        save_checked({"model": model.state_dict(), "arch": args.model, "classes": train_set.classes,
                      "dropout": args.dropout, "epoch": epoch + 1}, best_path)
    save_checked({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                  "epoch": epoch, "history": history, "best_f1": best_f1}, last_path)
    pd.DataFrame(history).to_csv(history_path, index=False)
    check_saved(history_path)

# Step 6: one row in the hyperparameter table (validation numbers only; test columns stay empty)
check_saved(best_path)                                         # a finished run must have its best model
total_parameters, trained_parameters = count_parameters(model)
save_run(results, {"run": run, "model": args.model, "study": args.study, "dataset": args.dataset, "mask": args.mask_overlay, "aug": args.aug,
                   "lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout,
                   "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
                   "max_frames_per_video": args.max_frames_per_video, "mixup": args.mixup,
                   "label_smoothing": args.label_smoothing,
                   "epochs_run": len(history), "best_epoch": best_epoch(history),
                   "best_val_macro_f1": round(best_f1, 4), "parameters": total_parameters,
                   "trained_parameters": trained_parameters})
last_path.unlink(missing_ok=True)                             # finished: the resume file is not needed any more
print(f"Done. Best val macro-F1 {best_f1:.3f} (epoch {best_epoch(history)}). Row saved in hyperparameter_table.csv.\n"
      f"Only the validation winner is tested: evaluate.py --model {args.model} --run {run}"
      + (" --mask_overlay" if args.mask_overlay else ""))
