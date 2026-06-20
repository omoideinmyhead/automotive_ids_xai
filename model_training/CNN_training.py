import argparse
from pathlib import Path

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

from dataloader import NpyMmapWindowDataset
from CNN_model import DilatedCAN1DCNN


def evaluate(model, dataloader, device, criterion):
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                dtype=torch.float32,
                non_blocking=True,
            )

            logits = model(X)
            loss = criterion(logits, y)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            total_loss += loss.item() * X.size(0)

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy().astype(int))

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    avg_loss = total_loss / len(dataloader.dataset)

    acc = accuracy_score(all_labels, all_preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="binary",
        pos_label=1,
        zero_division=0
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = {
        "loss": avg_loss,
        "accuracy": acc,

        "precision": precision,
        "recall": recall,
        "f1": f1,

        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,

        "false_positive_rate": fpr,
        "false_negative_rate": fnr,

        "confusion_matrix": cm,
    }

    return metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    # train_dataset = NpzWindowDataset(args.train_npz)
    # val_dataset = NpzWindowDataset(args.val_npz)

    train_dataset = NpyMmapWindowDataset(args.train_npy)
    val_dataset = NpyMmapWindowDataset(args.val_npy)

    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Train files: {len(train_dataset.files)}")
    print(f"Val files: {len(val_dataset.files)}")

    loader_kwargs = {
    "batch_size": args.batch_size,
    "num_workers": args.num_workers,
    "pin_memory": device.type == "cuda",
    }

    if args.num_workers > 0:
        loader_kwargs.update(
            {
                "persistent_workers": True,
                "prefetch_factor": 2,
            }
        )

    # train_loader = DataLoader(
    #     train_dataset,
    #     shuffle=True,
    #     **loader_kwargs,
    # )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    model = DilatedCAN1DCNN(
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
        positive_weight_value = num_negative / max(num_positive, 1)
    else:
        positive_weight_value = 1.0

    positive_weight = torch.tensor([positive_weight_value], dtype=torch.float32, device=device)
    print(f"Using pos_weight: {positive_weight_value:.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    best_val_score = -1.0
    epochs_without_improvement = 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = output_dir / "best_dilated_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for X, y in progress:
            X = X.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                dtype=torch.float32,
                non_blocking=True,
            )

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
        print(f"Val attack prec:   {val_metrics['precision']:.4f}")
        print(f"Val attack recall: {val_metrics['recall']:.4f}")
        print(f"Val attack F1:     {val_metrics['f1']:.4f}")

        print(f"Val macro F1:      {val_metrics['macro_f1']:.4f}")
        print(f"Val FPR:           {val_metrics['false_positive_rate']:.4f}")
        print(f"Val FNR:           {val_metrics['false_negative_rate']:.4f}")
        print("Val confusion matrix:")
        print(val_metrics["confusion_matrix"])
        print("=" * 60 + "\n")

        current_score = val_metrics[args.monitor]

        if current_score > best_val_score:
            best_val_score = current_score
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "positive_weight": positive_weight_value,
                    "best_val_score": best_val_score,
                    "monitor": args.monitor,
                    "epoch": epoch,
                    "val_metrics": {
                        "loss": val_metrics["loss"],
                        "accuracy": val_metrics["accuracy"],
                        "precision": val_metrics["precision"],
                        "recall": val_metrics["recall"],
                        "f1": val_metrics["f1"],
                        "macro_precision": val_metrics["macro_precision"],
                        "macro_recall": val_metrics["macro_recall"],
                        "macro_f1": val_metrics["macro_f1"],
                        "false_positive_rate": val_metrics["false_positive_rate"],
                        "false_negative_rate": val_metrics["false_negative_rate"],
                        "confusion_matrix": val_metrics["confusion_matrix"].tolist(),
                    },
                },
                best_model_path
            )

            print(
                f"Saved best model to {best_model_path}, "
                f"best_val_{args.monitor}={best_val_score:.4f}"
            )

        else:
            epochs_without_improvement += 1
            print(
                f"No improvement in val {args.monitor}. "
                f"Patience: {epochs_without_improvement}/{args.patience}"
            )

            if epochs_without_improvement >= args.patience:
                print(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best val {args.monitor}: {best_val_score:.4f}"
                )
                break
    print(f"Training finished. Best val {args.monitor}: {best_val_score:.4f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    # parser.add_argument("--train_npz", type=str, default="processed/train")
    # parser.add_argument("--val_npz", type=str, default="processed/val")
    parser.add_argument(
        "--train_npy",
        type=str,
        default="processed_npy/train",
    )
    parser.add_argument(
        "--val_npy",
        type=str,
        default="processed_npy/val",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/cnn_baseline")

    parser.add_argument("--in_channels", type=int, default=73)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--monitor", type=str, default="macro_f1", choices=["f1", "macro_f1"])

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()