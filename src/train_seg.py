# Train a Part B polyp segmentation model on the HyperKvasir segmentation train split.
# Saves a checkpoint every epoch and resumes from it (Colab disconnects).
# The best epoch (highest mean val Dice) is kept for evaluate_seg.py. The test sets are NOT used here.
# After the run, one row is added to results/segmentation_hyperparameter_table.csv.
# Run:  python src/train_seg.py --model unet_resnet34 --loss bce+dice --lr 1e-4 --batch_size 16 --epochs 30
# Research project only, not a diagnostic tool.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from data import ROOT, WORKERS
from data_seg import SegDataset
from models_cls import count_parameters
from models_seg import build_seg_model, make_loss, seg_metrics
from seg_hparams import save_seg_run, seg_row, seg_run_name

# Step 1: options; the run name holds the settings, so runs never overwrite each other
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["unet", "unet_resnet34", "unet_resnet50"])
parser.add_argument("--loss", default="bce+dice", choices=["bce", "dice", "bce+dice"])
parser.add_argument("--lr", type=float, default=1e-4)          # learning rate
parser.add_argument("--batch_size", type=int, default=16)      # images per update step
parser.add_argument("--epochs", type=int, default=30)          # passes over the training set
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
args = parser.parse_args()
name = seg_run_name(args.model, args.loss, args.lr, args.batch_size, args.epochs)
checkpoints, results = Path(args.checkpoints), Path(args.results)
checkpoints.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)                                          # same random start every time
device = "cuda" if torch.cuda.is_available() else "cpu"

# Step 2: data: HyperKvasir train (with augmentation) and val (without)
train_set = SegDataset("hyperkvasir", "train", augment=True)
val_set = SegDataset("hyperkvasir", "val")
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=WORKERS, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=WORKERS, pin_memory=True)
print(f"{name}: train {len(train_set)}, val {len(val_set)} images, device {device}")

# Step 3: model, loss, optimiser (Adam)
model = build_seg_model(args.model).to(device)
loss_fn = make_loss(args.loss)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)


def run_epoch(loader, train):
    """One pass over a loader. Updates the model only if train=True. Returns mean loss and mean Dice per image."""
    model.train(train)
    total_loss, dice = 0.0, []
    with torch.set_grad_enabled(train):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            if train:
                optimizer.zero_grad()                          # clear old gradients
                loss.backward()                                # compute new gradients
                optimizer.step()                               # update the weights
            total_loss += loss.item() * len(images)
            dice += seg_metrics(logits.detach(), masks)["dice"]
    return total_loss / len(loader.dataset), float(np.mean(dice))


# Step 4: resume from the last checkpoint if there is one
last_path, best_path = checkpoints / f"{name}_last.pt", checkpoints / f"{name}_best.pt"
start, history, best_dice = 0, [], -1.0
if last_path.exists():
    state = torch.load(last_path, map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start, history, best_dice = state["epoch"] + 1, state["history"], state["best_dice"]
    print(f"Resuming after epoch {start}")

# Step 5: train; after every epoch save the history, the best model and a checkpoint
for epoch in range(start, args.epochs):
    train_loss, train_dice = run_epoch(train_loader, train=True)
    val_loss, val_dice = run_epoch(val_loader, train=False)
    history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_dice": train_dice,
                    "val_loss": val_loss, "val_dice": val_dice})
    print(f"Epoch {epoch + 1}/{args.epochs}: train loss {train_loss:.3f} Dice {train_dice:.3f} | "
          f"val loss {val_loss:.3f} Dice {val_dice:.3f}")
    if val_dice > best_dice:                                   # best so far on validation: keep it
        best_dice = val_dice
        torch.save({"model": model.state_dict(), "model_name": args.model, "epoch": epoch + 1}, best_path)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "history": history, "best_dice": best_dice}, last_path)
    pd.DataFrame(history).to_csv(results / f"{name}_history.csv", index=False)
# Step 6: one row in the segmentation table (validation numbers only; test columns stay empty)
save_seg_run(results, seg_row(results, name, args.model, args.loss, args.lr, args.batch_size, args.epochs,
                              count_parameters(model)[0]))
print(f"Done. Best val Dice {best_dice:.3f}. Test it with: python src/evaluate_seg.py --run {name}")
