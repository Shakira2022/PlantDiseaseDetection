"""Evaluate completed checkpoints once on the held-out test split."""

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
    parser.add_argument("--data", type=Path, default=Path("data/splits/plantvillage_all_modalities_audited"))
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
    train_root, test_root = modality_root / "train", modality_root / "test"
    classes = sorted(p.name for p in train_root.iterdir() if p.is_dir())
    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_data = ImageFolderDataset(test_root, classes, eval_transform)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    train_counts = np.bincount([label for _, label in ImageFolderDataset(
        train_root, classes, eval_transform).samples], minlength=len(classes))
    class_weights = torch.tensor(len(train_counts) and train_counts.sum() /
                                 (len(classes) * np.maximum(train_counts, 1)),
                                 dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    modality_out = args.output / args.modality
    summary_path = modality_out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"modality": args.modality, "models": {}}
    labels = list(range(len(classes)))
    for name in args.models:
        model_dir = modality_out / name
        best_path = model_dir / "best.pt"
        if not best_path.exists():
            raise FileNotFoundError(f"Missing trained best checkpoint: {best_path}")
        model, _ = build_model(name, len(classes))
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
        model.to(device)
        test_loss, y_true, y_pred, filenames = evaluate(model, loader, loss_fn, device)
        report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        scores = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        metrics = {"test_loss": test_loss, "test_accuracy": accuracy_score(y_true, y_pred),
                   "macro_precision": scores[0].mean(), "macro_recall": scores[1].mean(),
                   "macro_f1": scores[2].mean(), "report": report}
        (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        with (model_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("class", "precision", "recall", "f1-score", "support"))
            for label in classes:
                values = report[label]
                writer.writerow((label, values["precision"], values["recall"],
                                 values["f1-score"], values["support"]))
        with (model_dir / "test_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("filename", "true_class", "predicted_class", "correct"))
            writer.writerows((file, classes[y], classes[p], y == p)
                             for file, y, p in zip(filenames, y_true, y_pred))
        np.savetxt(model_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
        display = ConfusionMatrixDisplay(matrix, display_labels=classes)
        fig, ax = plt.subplots(figsize=(18, 18))
        display.plot(ax=ax, xticks_rotation="vertical", colorbar=False)
        fig.tight_layout(); fig.savefig(model_dir / "confusion_matrix.png", dpi=160); plt.close(fig)
        history_path = model_dir / "history.csv"
        with history_path.open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in history]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(epochs, [float(row["train_loss"]) for row in history], label="train")
        axes[0].plot(epochs, [float(row["val_loss"]) for row in history], label="validation")
        axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")
        axes[1].plot(epochs, [float(row["val_accuracy"]) for row in history], label="validation accuracy")
        axes[1].set_title("Validation accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
        fig.tight_layout(); fig.savefig(model_dir / "learning_curves.png", dpi=160); plt.close(fig)
        summary.setdefault("models", {})[name] = {key: metrics[key] for key in
            ("test_loss", "test_accuracy", "macro_precision", "macro_recall", "macro_f1")}
        print(f"{args.modality}/{name}: test accuracy={metrics['test_accuracy']:.4f}; "
              f"macro F1={metrics['macro_f1']:.4f}", flush=True)
        del model

    summary_path.write_text(json.dumps(summary, indent=2))
    with (modality_out / "model_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "test_accuracy", "macro_precision", "macro_recall", "macro_f1"))
        for name, values in summary["models"].items():
            if "test_accuracy" in values:
                writer.writerow((name, values["test_accuracy"], values["macro_precision"],
                                 values["macro_recall"], values["macro_f1"]))


if __name__ == "__main__":
    main()
