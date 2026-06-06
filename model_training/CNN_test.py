import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from dataloader import NpzWindowDataset
from CNN_model import BasicCAN1DCNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_npz", type=str, default="processed/test.npz")
    parser.add_argument("--checkpoint", type=str, default="outputs/cnn_baseline/best_basic_cnn.pt")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    dataset = NpzWindowDataset(args.test_npz)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_args = checkpoint["args"]

    model = BasicCAN1DCNN(
        in_channels=model_args["in_channels"],
        hidden_channels=model_args["hidden_channels"],
        dropout=model_args["dropout"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)

            logits = model(X)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.numpy())

    all_probs = np.concatenate(all_probs)
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels).astype(int)

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="binary",
        zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds)

    print("\nTest results")
    print("=" * 60)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print("Confusion matrix:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=["benign", "attack"], zero_division=0))


if __name__ == "__main__":
    main()