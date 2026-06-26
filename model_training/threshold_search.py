import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import NpyMmapWindowDataset
from CNN_model import DilatedCAN1DCNN


def safe_div(numerator, denominator):
    return numerator / denominator if denominator > 0 else 0.0


def calculate_metrics(labels, probabilities, threshold):
    predictions = probabilities >= threshold
    positives = labels == 1
    negatives = ~positives

    tp = int(np.sum(predictions & positives))
    fp = int(np.sum(predictions & negatives))
    fn = int(np.sum((~predictions) & positives))
    tn = int(np.sum((~predictions) & negatives))

    attack_precision = safe_div(tp, tp + fp)
    attack_recall = safe_div(tp, tp + fn)
    attack_f1 = safe_div(
        2 * attack_precision * attack_recall,
        attack_precision + attack_recall,
    )

    benign_precision = safe_div(tn, tn + fn)
    benign_recall = safe_div(tn, tn + fp)
    benign_f1 = safe_div(
        2 * benign_precision * benign_recall,
        benign_precision + benign_recall,
    )

    return {
        "threshold": float(threshold),
        "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
        "attack_precision": attack_precision,
        "attack_recall": attack_recall,
        "attack_f1": attack_f1,
        "macro_precision": (attack_precision + benign_precision) / 2,
        "macro_recall": (attack_recall + benign_recall) / 2,
        "macro_f1": (attack_f1 + benign_f1) / 2,
        "fpr": safe_div(fp, fp + tn),
        "fnr": safe_div(fn, fn + tp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def collect_predictions(model, dataloader, device):
    model.eval()

    probability_batches = []
    label_batches = []

    with torch.no_grad():
        for X, y in tqdm(dataloader, desc="Validation inference"):
            X = X.to(device, non_blocking=True)

            logits = model(X)

            if logits.ndim == 2 and logits.shape[1] == 1:
                logits = logits.squeeze(1)

            if logits.ndim != 1:
                raise RuntimeError(
                    f"Unexpected logits shape: {logits.shape}"
                )

            probabilities = torch.sigmoid(logits)

            probability_batches.append(
                probabilities.cpu().numpy()
            )
            label_batches.append(
                y.numpy().astype(np.int64)
            )

    return (
        np.concatenate(probability_batches),
        np.concatenate(label_batches),
    )


def search_thresholds(labels, probabilities):
    # First perform a coarse search.
    coarse_thresholds = np.arange(0.01, 1.00, 0.01)

    coarse_results = [
        calculate_metrics(labels, probabilities, threshold)
        for threshold in coarse_thresholds
    ]

    coarse_best = max(
        coarse_results,
        key=lambda result: result["macro_f1"],
    )

    # Then perform a finer search around the coarse optimum.
    lower = max(0.001, coarse_best["threshold"] - 0.03)
    upper = min(0.999, coarse_best["threshold"] + 0.03)

    fine_thresholds = np.arange(
        lower,
        upper + 0.0005,
        0.001,
    )

    fine_results = [
        calculate_metrics(labels, probabilities, threshold)
        for threshold in fine_thresholds
    ]

    best_result = max(
        fine_results,
        key=lambda result: result["macro_f1"],
    )

    return coarse_results + fine_results, best_result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--val_npy",
        type=str,
        default="/opt/dlami/nvme/ubuntu/thesis-data/processed_npy/val",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/ubuntu/outputs/cnn_baseline/threshold_search",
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

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    training_args = checkpoint["args"]

    model = DilatedCAN1DCNN(
        in_channels=training_args.get("in_channels", 82),
        hidden_channels=training_args.get("hidden_channels", 64),
        dropout=training_args.get("dropout", 0.3),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    dataset = NpyMmapWindowDataset(args.val_npy)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }

    if args.num_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )

    dataloader = DataLoader(dataset, **loader_kwargs)

    probabilities, labels = collect_predictions(
        model,
        dataloader,
        device,
    )

    results, best_result = search_thresholds(
        labels,
        probabilities,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save predictions so threshold search does not require
    # repeating model inference.
    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        probabilities=probabilities.astype(np.float32),
        labels=labels.astype(np.uint8),
    )

    with (output_dir / "threshold_results.csv").open(
        "w",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

    with (output_dir / "best_threshold.json").open("w") as file:
        json.dump(best_result, file, indent=2)

    print("\nBest validation threshold")
    print("=" * 60)

    for name, value in best_result.items():
        print(f"{name}: {value}")

    print("=" * 60)


if __name__ == "__main__":
    main()