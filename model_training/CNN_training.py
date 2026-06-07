import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

from dataloader import NpzWindowDataset
from CNN_model import BasicCAN1DCNN


def evaluate(model, dataloader, device, criterion):
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            total_loss += loss.item() * X.size(0)

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels).astype(int)

    avg_loss = total_loss / len(dataloader.dataset)

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="binary",
        zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)

    metrics = {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
    }

    return metrics


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    train_dataset = NpzWindowDataset(args.train_npz)
    val_dataset = NpzWindowDataset(args.val_npz)

    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Train files: {len(train_dataset.files)}")
    print(f"Val files: {len(val_dataset.files)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    model = BasicCAN1DCNN(
        in_channels=args.in_channels,
        hidden_channels=args.hidden_channels,
        dropout=args.dropout
    ).to(device)

    # Handle class imbalance
    label_counts = train_dataset.get_label_counts()
    num_negative = label_counts[0]
    num_positive = label_counts[1]

    print(f"Train label count: benign={num_negative}, attack={num_positive}")

    if num_positive > 0:
        pos_weight_value = num_negative / max(num_positive, 1)
    else:
        pos_weight_value = 1.0

    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    print(f"Using pos_weight: {pos_weight_value:.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    best_val_f1 = -1.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = output_dir / "best_basic_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for X, y in progress:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X.size(0)
            progress.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_dataset)

        val_metrics = evaluate(model, val_loader, device, criterion)

        print("\n" + "=" * 60)
        print(f"Epoch {epoch}")
        print(f"Train loss: {avg_train_loss:.4f}")
        print(f"Val loss:   {val_metrics['loss']:.4f}")
        print(f"Val acc:    {val_metrics['accuracy']:.4f}")
        print(f"Val prec:   {val_metrics['precision']:.4f}")
        print(f"Val recall: {val_metrics['recall']:.4f}")
        print(f"Val F1:     {val_metrics['f1']:.4f}")
        print("Val confusion matrix:")
        print(val_metrics["confusion_matrix"])
        print("=" * 60 + "\n")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_val_f1": best_val_f1,
                    "epoch": epoch,
                },
                best_model_path
            )

            print(f"Saved best model to {best_model_path}, best_val_f1={best_val_f1:.4f}")

    print(f"Training finished. Best val F1: {best_val_f1:.4f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_npz", type=str, default="processed/train")
    parser.add_argument("--val_npz", type=str, default="processed/val")
    parser.add_argument("--output_dir", type=str, default="outputs/cnn_baseline")

    parser.add_argument("--in_channels", type=int, default=73)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()