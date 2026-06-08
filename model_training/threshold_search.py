import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    accuracy_score,
)

from dataloader import NpzWindowDataset
from CNN_model import DilatedCAN1DCNN


def compute_metrics(labels, probs, threshold):
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(labels, preds)

    # per-class metrics: class 0 = benign, class 1 = attack
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=[0, 1],
        zero_division=0
    )

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0
    )

    precision_attack, recall_attack, f1_attack, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0
    )

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(acc),

        "benign_precision": float(precision_per_class[0]),
        "benign_recall": float(recall_per_class[0]),
        "benign_f1": float(f1_per_class[0]),

        "attack_precision": float(precision_attack),
        "attack_recall": float(recall_attack),
        "attack_f1": float(f1_attack),

        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),

        "fpr": float(fpr),
        "fnr": float(fnr),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--val_npz", type=str, default="processed/val")
    parser.add_argument("--checkpoint", type=str, default="outputs/dilated_cnn_avgmax/best_basic_cnn.pt")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="outputs/threshold_search")
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    dataset = NpzWindowDataset(args.val_npz)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    checkpoint = torch.load(
    args.checkpoint,
    map_location=device,
    weights_only=False
    )
    model_args = checkpoint["args"]

    model = DilatedCAN1DCNN(
        in_channels=model_args["in_channels"],
        hidden_channels=model_args["hidden_channels"],
        dropout=model_args["dropout"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"Best val macro/F1 from training: {checkpoint.get('best_val_f1')}")

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)

            logits = model(X)
            probs = torch.sigmoid(logits)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels).astype(int)

    print(f"Labels count: benign={(labels == 0).sum()}, attack={(labels == 1).sum()}")
    print(f"Prob stats:")
    print(f"  min={probs.min():.4f}")
    print(f"  max={probs.max():.4f}")
    print(f"  mean={probs.mean():.4f}")
    print(f"  median={np.median(probs):.4f}")

    thresholds = np.arange(0.05, 0.96, 0.05)

    results = []
    for threshold in thresholds:
        metrics = compute_metrics(labels, probs, threshold)
        results.append(metrics)

        print(
            f"thr={threshold:.2f} | "
            f"macro_f1={metrics['macro_f1']:.4f} | "
            f"attack_f1={metrics['attack_f1']:.4f} | "
            f"attack_rec={metrics['attack_recall']:.4f} | "
            f"attack_prec={metrics['attack_precision']:.4f} | "
            f"FPR={metrics['fpr']:.4f} | "
            f"FNR={metrics['fnr']:.4f}"
        )

    best_by_macro_f1 = max(results, key=lambda x: x["macro_f1"])
    best_by_attack_f1 = max(results, key=lambda x: x["attack_f1"])

    print("\nBest by macro F1:")
    print(json.dumps(best_by_macro_f1, indent=2))

    print("\nBest by attack F1:")
    print(json.dumps(best_by_attack_f1, indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "val_threshold_search.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "checkpoint": args.checkpoint,
                "val_path": args.val_npz,
                "results": results,
                "best_by_macro_f1": best_by_macro_f1,
                "best_by_attack_f1": best_by_attack_f1,
            },
            f,
            indent=2
        )

    print(f"\nSaved threshold search results to: {output_path}")


if __name__ == "__main__":
    main()