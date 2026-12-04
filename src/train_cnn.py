# Fine-tune EfficientNet-B0 (pretrained on ImageNet) for Part A.
# Class-weighted cross-entropy, Adam. Saves a checkpoint every epoch and resumes from it
# (Colab disconnects). The best epoch (highest val macro-F1) is kept for evaluate.py.
# The test set is NOT used here.
# Run:  python src/train_cnn.py --dataset hyperkvasir --lr 3e-4 --batch_size 32 --epochs 15 --dropout 0.2
# Research project only, not a diagnostic tool.

import argparse                                 # built-in: read options from the command line
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from data import ROOT, EndoscopyDataset, class_weights, suffix
from models_cls import build_efficientnet

# Step 1: options
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["hyperkvasir", "kvasir_capsule"])
parser.add_argument("--lr", type=float, default=3e-4)          # learning rate: size of each update step
parser.add_argument("--batch_size", type=int, default=32)      # images per update step
parser.add_argument("--epochs", type=int, default=15)          # passes over the training set
parser.add_argument("--dropout", type=float, default=0.2)      # share of features switched off during training
parser.add_argument("--run", default="efficientnet")           # name of this run (used in file names)
parser.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
parser.add_argument("--results", default=str(ROOT / "results"))
parser.add_argument("--mask_overlay", action="store_true")     # black out the HyperKvasir overlay box
args = parser.parse_args()
name = f"{args.dataset}_{args.run}{suffix(args.mask_overlay)}"   # masked runs end in _masked
checkpoints, results = Path(args.checkpoints), Path(args.results)
checkpoints.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)                                          # same random start every time
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# Step 2: data
train_set = EndoscopyDataset(args.dataset, "train", mask_overlay=args.mask_overlay)
val_set = EndoscopyDataset(args.dataset, "val", train_set.classes, args.mask_overlay)
train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=2, pin_memory=True)
print(f"Classes: {train_set.classes}\nTrain {len(train_set)}, val {len(val_set)} images")

# Step 3: model, class-weighted loss, optimiser
model = build_efficientnet(len(train_set.classes), args.dropout).to(device)
loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_set).to(device))
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)


def run_epoch(loader, train):
    """One pass over a loader. Updates the model only if train=True. Returns loss, accuracy, macro-F1."""
    model.train(train)                                         # train mode: dropout on; eval mode: off
    total_loss, labels, preds = 0.0, [], []
    with torch.set_grad_enabled(train):                        # gradients only needed for training
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            scores = model(images)
            loss = loss_fn(scores, targets)
            if train:
                optimizer.zero_grad()                          # clear old gradients
                loss.backward()                                # compute new gradients
                optimizer.step()                               # update the weights
            total_loss += loss.item() * len(targets)
            labels += targets.tolist()
            preds += scores.argmax(dim=1).tolist()
    accuracy = sum(l == p for l, p in zip(labels, preds)) / len(labels)
    return total_loss / len(labels), accuracy, float(f1_score(labels, preds, average="macro"))


# Step 4: resume from the last checkpoint if there is one
last_path, best_path = checkpoints / f"{name}_last.pt", checkpoints / f"{name}_best.pt"
start, history, best_f1 = 0, [], -1.0
if last_path.exists():
    state = torch.load(last_path, map_location=device)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start, history, best_f1 = state["epoch"] + 1, state["history"], state["best_f1"]
    print(f"Resuming after epoch {start}")

# Step 5: train; after every epoch save the history, the best model and a checkpoint
for epoch in range(start, args.epochs):
    train_loss, train_acc, train_f1 = run_epoch(train_loader, train=True)
    val_loss, val_acc, val_f1 = run_epoch(val_loader, train=False)
    history.append({"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "train_macro_f1": train_f1,
                    "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1})
    print(f"Epoch {epoch + 1}/{args.epochs}: train loss {train_loss:.3f} acc {train_acc:.3f} | "
          f"val loss {val_loss:.3f} acc {val_acc:.3f} macro-F1 {val_f1:.3f}")
    if val_f1 > best_f1:                                       # best so far on validation: keep it
        best_f1 = val_f1
        torch.save({"model": model.state_dict(), "classes": train_set.classes,
                    "dropout": args.dropout, "epoch": epoch + 1}, best_path)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "history": history, "best_f1": best_f1}, last_path)
    pd.DataFrame(history).to_csv(results / f"{name}_history.csv", index=False)
print(f"Done. Best val macro-F1 {best_f1:.3f}. Test it with evaluate.py --model efficientnet --run {args.run}"
      + (" --mask_overlay" if args.mask_overlay else ""))
