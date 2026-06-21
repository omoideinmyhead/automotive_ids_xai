import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm

from dataloader import NpyMmapWindowDataset
from CNN_model import DilatedCAN1DCNN


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--test_npy",
        type=str,
        default="../processed_npy/test",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/home/ubuntu/outputs/cnn_baseline/best_dilated_cnn.pt",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.895,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/ubuntu/outputs/cnn_baseline/test_evaluation",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(
            f"Threshold must be between 0 and 1, got {args.threshold}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not args.cpu
        else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Decision threshold: {args.threshold}")

    dataset = NpyMmapWindowDataset(args.test_npy)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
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

    loader = DataLoader(
        dataset,
        **loader_kwargs,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model_args = checkpoint["args"]

    model = DilatedCAN1DCNN(
        in_channels=model_args["in_channels"],
        hidden_channels=model_args["hidden_channels"],
        dropout=model_args["dropout"],
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}")
    print(f"Checkpoint monitor: {checkpoint.get('monitor')}")
    print(
        f"Best validation score: "
        f"{checkpoint.get('best_val_score')}"
    )

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for X, y in tqdm(loader, desc="Test inference"):
            X = X.to(
                device,
                non_blocking=True,
            )

            logits = model(X)

            # Support both (batch,) and (batch, 1) model outputs.
            if logits.ndim == 2 and logits.shape[1] == 1:
                logits = logits.squeeze(1)

            if logits.ndim != 1:
                raise RuntimeError(
                    f"Unexpected logits shape: {logits.shape}"
                )

            probs = torch.sigmoid(logits)

            all_probs.append(
                probs.cpu().numpy()
            )
            all_labels.append(
                y.cpu().numpy().astype(np.int64)
            )

    all_probs = np.concatenate(all_probs).reshape(-1)
    all_labels = np.concatenate(all_labels).reshape(-1)

    if len(all_probs) != len(all_labels):
        raise RuntimeError(
            f"Probability/label length mismatch: "
            f"{len(all_probs)} vs {len(all_labels)}"
        )

    all_preds = (
        all_probs >= args.threshold
    ).astype(np.int64)

    accuracy = accuracy_score(
        all_labels,
        all_preds,
    )

    attack_precision, attack_recall, attack_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_preds,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
    )

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_preds,
            average="macro",
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        all_labels,
        all_preds,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    fnr = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0.0
    )

    report = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        target_names=["benign", "attack"],
        zero_division=0,
        digits=4,
    )

    results = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_path": args.test_npy,
        "threshold": args.threshold,
        "num_samples": int(len(all_labels)),
        "accuracy": float(accuracy),
        "attack_precision": float(attack_precision),
        "attack_recall": float(attack_recall),
        "attack_f1": float(attack_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }

    print("\nTest results")
    print("=" * 60)
    print(f"Threshold:         {args.threshold:.3f}")
    print(f"Number of samples: {len(all_labels)}")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Attack precision:  {attack_precision:.4f}")
    print(f"Attack recall:     {attack_recall:.4f}")
    print(f"Attack F1:         {attack_f1:.4f}")
    print(f"Macro precision:   {macro_precision:.4f}")
    print(f"Macro recall:      {macro_recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"FPR:               {fpr:.4f}")
    print(f"FNR:               {fnr:.4f}")
    print("\nConfusion matrix:")
    print(cm)
    print("\nClassification report:")
    print(report)
    print("=" * 60)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = output_dir / "test_results.json"

    with results_path.open("w") as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    # Optional but useful for later analysis, ROC/PR curves,
    # calibration, and per-category evaluation.
    predictions_path = (
        output_dir / "test_predictions.npz"
    )

    np.savez_compressed(
        predictions_path,
        probabilities=all_probs.astype(np.float32),
        predictions=all_preds.astype(np.uint8),
        labels=all_labels.astype(np.uint8),
    )

    print(f"\nSaved results to: {results_path}")
    print(f"Saved predictions to: {predictions_path}")


if __name__ == "__main__":
    main()