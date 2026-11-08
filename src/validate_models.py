"""Evaluate saved best checkpoints on the validation split only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from train_models import (IMAGENET_MEAN, IMAGENET_STD, MODEL_NAMES,
                          ImageFolderDataset, build_model, evaluate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path("data/splits/plantvillage_all_modalities_audited"))
    parser.add_argument("--modality", choices=("color", "grayscale", "segmented"), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/plantvillage_full"))
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modality_root = args.data / args.modality
    train_root, validation_root = modality_root / "train", modality_root / "val"
    classes = sorted(path.name for path in train_root.iterdir() if path.is_dir())
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    validation_data = ImageFolderDataset(validation_root, classes, transform)
    loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    train_counts = np.bincount(
        [label for _, label in ImageFolderDataset(train_root, classes, transform).samples],
        minlength=len(classes),
    )
    weights = torch.tensor(train_counts.sum() / (len(classes) * np.maximum(train_counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    labels = list(range(len(classes)))
    modality_out = args.output / args.modality

    for name in args.models:
        model_dir = modality_out / name
        best_path = model_dir / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(f"Missing trained best checkpoint: {best_path}")
        model, _ = build_model(name, len(classes))
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
        model.to(device)
        loss, targets, predictions, filenames = evaluate(model, loader, loss_fn, device)
        report = classification_report(targets, predictions, labels=labels, target_names=classes,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(targets, predictions, labels=labels)
        scores = precision_recall_fscore_support(targets, predictions, labels=labels, zero_division=0)
        metrics = {
            "validation_loss": loss,
            "validation_accuracy": accuracy_score(targets, predictions),
            "macro_precision": scores[0].mean(), "macro_recall": scores[1].mean(),
            "macro_f1": scores[2].mean(), "report": report,
        }
        (model_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2))
        with (model_dir / "validation_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("filename", "true_class", "predicted_class", "correct"))
            writer.writerows((file, classes[y], classes[p], y == p)
                             for file, y, p in zip(filenames, targets, predictions))
        np.savetxt(model_dir / "validation_confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
        display = ConfusionMatrixDisplay(matrix, display_labels=classes)
        fig, ax = plt.subplots(figsize=(18, 18))
        display.plot(ax=ax, xticks_rotation="vertical", colorbar=False)
        fig.tight_layout()
        fig.savefig(model_dir / "validation_confusion_matrix.png", dpi=160)
        plt.close(fig)
        print(f"{args.modality}/{name}: validation accuracy={metrics['validation_accuracy']:.4f}; "
              f"macro F1={metrics['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
