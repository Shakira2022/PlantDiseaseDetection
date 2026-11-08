"""Train three image-classification families and evaluate on one held-out test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODEL_NAMES = ("custom_cnn", "resnet18", "mobilenet_v3_small")


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, classes: list[str], transform):
        self.transform = transform
        self.class_to_idx = {name: index for index, name in enumerate(classes)}
        self.samples = []
        for name in classes:
            folder = root / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Expected class directory {folder}")
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    self.samples.append((path, self.class_to_idx[name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image), label, path.name


class SmallCNN(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, classes))

    def forward(self, value):
        return self.classifier(self.features(value))


def build_model(name: str, classes: int):
    if name == "custom_cnn":
        return SmallCNN(classes), 1e-3
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model, 1e-4
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
        return model, 1e-4
    raise ValueError(name)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum, seen, predictions, targets, names = 0.0, 0, [], [], []
    with torch.inference_mode():
        for images, labels, filenames in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * labels.size(0)
            seen += labels.size(0)
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.cpu().tolist())
            names.extend(filenames)
    return loss_sum / max(1, seen), np.asarray(targets), np.asarray(predictions), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/splits/plantvillage_all_modalities_audited"))
    parser.add_argument("--modality", choices=("color", "grayscale", "segmented"), default="color",
                        help="Representation to train/evaluate; run separately for a fair modality comparison.")
    parser.add_argument("--output", type=Path, default=Path("results/plantvillage"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Deterministic per-class fraction of the training split (0, 1].")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--resume", action="store_true",
                        help="Resume each model from its last epoch checkpoint when available.")
    parser.add_argument("--defer-test", action="store_true",
                        help="Do not load or evaluate the held-out test set during training.")
    args = parser.parse_args()
    if not 0 < args.train_fraction <= 1:
        parser.error("--train-fraction must be in (0, 1]")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modality_root = args.data / args.modality
    train_root, val_root, test_root = (modality_root / "train", modality_root / "val",
                                       modality_root / "test")
    classes = sorted(path.name for path in train_root.iterdir() if path.is_dir())
    args.output = args.output / args.modality
    args.output.mkdir(parents=True, exist_ok=True)
    train_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_data = ImageFolderDataset(train_root, classes, train_transform)
    val_data = ImageFolderDataset(val_root, classes, eval_transform)
    # Keep the held-out test split untouched until the final evaluation stage.
    test_data = None if args.defer_test else ImageFolderDataset(test_root, classes, eval_transform)
    full_train_count = len(train_data)
    if args.train_fraction < 1:
        rng = random.Random(SEED)
        selected = []
        for class_id in range(len(classes)):
            class_samples = [sample for sample in train_data.samples if sample[1] == class_id]
            rng.shuffle(class_samples)
            keep = max(1, round(len(class_samples) * args.train_fraction))
            selected.extend(class_samples[:keep])
        train_data.samples = sorted(selected, key=lambda sample: (sample[1], sample[0].name))
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers,
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    test_loader = None if test_data is None else DataLoader(test_data, shuffle=False, **loader_args)
    manifest_path = args.data / "manifest.csv"
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
    train_targets = np.asarray([label for _, label in train_data.samples])
    frequencies = np.bincount(train_targets, minlength=len(classes))
    class_weights = torch.tensor(len(train_targets) / (len(classes) * np.maximum(frequencies, 1)),
                                 dtype=torch.float32, device=device)
    summary = {"modality": args.modality, "seed": SEED, "device": str(device), "cpu": platform.processor() or platform.machine(),
               "torch": torch.__version__,
               "torchvision": __import__("torchvision").__version__, "classes": classes,
              "counts": {"train_available": full_train_count, "train_used": len(train_data),
                          "val": len(val_data),
                          "test": None if test_data is None else len(test_data)},
               "train_used_per_class": {label: int(frequencies[index]) for index, label in enumerate(classes)},
               "train_fraction": args.train_fraction,
               "image_size": args.image_size, "batch_size": args.batch_size, "epochs_max": args.epochs,
               "patience": args.patience, "optimizer": "AdamW", "scheduler": "ReduceLROnPlateau",
               "scheduler_factor": 0.5, "scheduler_patience": 1, "weight_decay": 1e-4,
               "learning_rates": {"custom_cnn": 1e-3, "resnet18": 1e-4, "mobilenet_v3_small": 1e-4},
               "gradient_accumulation": 1,
               "loss": "class-weighted cross entropy", "augmentations": ["horizontal flip", "vertical flip", "rotation ±15°"],
               "pretrained_weights": {"resnet18": "ResNet18_Weights.DEFAULT",
                                      "mobilenet_v3_small": "MobileNet_V3_Small_Weights.DEFAULT"},
               "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
               "split_manifest_sha256": manifest_hash, "models": {}}
    summary_path = args.output / "summary.json"
    if args.resume and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        summary["models"].update(previous.get("models", {}))
    (args.output / "experiment_config.json").write_text(json.dumps(summary, indent=2))

    # Construct requested models before fitting any so missing pretrained weights
    # fail early rather than leaving a misleading partial comparison.
    built = {name: build_model(name, len(classes)) for name in args.models}
    for name, (model, lr) in built.items():
        print(f"\nTraining {name} on {device}; lr={lr}", flush=True)
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
        model_dir = args.output / name
        model_dir.mkdir(parents=True, exist_ok=True)
        if args.train_fraction != 1.0:
            raise ValueError("Full-data project runs require --train-fraction 1.0")
        run_signature = {"model": name, "modality": args.modality, "classes": classes,
                         "image_size": args.image_size, "batch_size": args.batch_size,
                         "train_fraction": args.train_fraction, "seed": SEED,
                         "split_manifest_sha256": manifest_hash}
        best_loss, stale, history, start_epoch = float("inf"), 0, [], 1
        last_path = model_dir / "last.pt"
        if args.resume and last_path.exists():
            checkpoint = torch.load(last_path, map_location=device, weights_only=False)
            if checkpoint.get("run_signature") != run_signature:
                raise ValueError(f"Cannot resume {name}: checkpoint settings or split do not match this run")
            model.load_state_dict(checkpoint["model_state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            best_loss = checkpoint["best_loss"]
            stale = checkpoint["stale"]
            history = checkpoint["history"]
            start_epoch = checkpoint["epoch"] + 1
            random.setstate(checkpoint["python_rng_state"])
            np.random.set_state(checkpoint["numpy_rng_state"])
            torch.set_rng_state(checkpoint["torch_rng_state"])
            if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
            print(f"Resuming {name} at epoch {start_epoch}/{args.epochs}", flush=True)
        elif args.resume and (model_dir / "best.pt").exists():
            # Older runs only stored best weights. Continue from those weights;
            # exact optimizer/RNG continuation requires the newer last.pt file.
            model.load_state_dict(torch.load(model_dir / "best.pt", map_location=device, weights_only=True))
            history_path = model_dir / "history.csv"
            if history_path.exists():
                with history_path.open(newline="", encoding="utf-8") as stream:
                    history = [{"epoch": int(row["epoch"]), "train_loss": float(row["train_loss"]),
                                "val_loss": float(row["val_loss"]), "val_accuracy": float(row["val_accuracy"])}
                               for row in csv.DictReader(stream)]
                if history:
                    start_epoch = max(row["epoch"] for row in history) + 1
                    best_loss = min(row["val_loss"] for row in history)
            print(f"Warm-starting {name} from best.pt at epoch {start_epoch}/{args.epochs}; "
                  "optimizer state is unavailable", flush=True)
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            train_loss, seen = 0.0, 0
            started = time.time()
            for batch_index, (images, labels, _) in enumerate(train_loader, start=1):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(images), labels)
                loss.backward(); optimizer.step()
                train_loss += loss.item() * labels.size(0); seen += labels.size(0)
                if batch_index % 100 == 0:
                    print(f"{name} epoch {epoch}: batch {batch_index}/{len(train_loader)}", flush=True)
            train_loss /= max(1, seen)
            val_loss, val_y, val_pred, _ = evaluate(model, val_loader, loss_fn, device)
            val_acc = accuracy_score(val_y, val_pred)
            scheduler.step(val_loss)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc})
            print(f"{name} epoch {epoch}/{args.epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_accuracy={val_acc:.4f} ({time.time()-started:.0f}s)", flush=True)
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
                torch.save(model.state_dict(), model_dir / "best.pt")
            else:
                stale += 1
            torch.save({
                "run_signature": run_signature,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_loss": best_loss,
                "stale": stale,
                "history": history,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            }, last_path)
            if stale >= args.patience:
                print(f"Early stopping {name} after epoch {epoch}", flush=True)
                break

        with (model_dir / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
        model.load_state_dict(torch.load(model_dir / "best.pt", map_location=device, weights_only=True))
        if args.defer_test:
            print(f"{name}: held-out test evaluation deferred by request", flush=True)
            del model, optimizer, scheduler
            continue
        test_loss, y_true, y_pred, filenames = evaluate(model, test_loader, loss_fn, device)
        labels = list(range(len(classes)))
        report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                       output_dict=True, zero_division=0)
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        pd = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        model_result = {"test_loss": test_loss, "test_accuracy": accuracy_score(y_true, y_pred),
                        "macro_precision": pd[0].mean(), "macro_recall": pd[1].mean(),
                        "macro_f1": pd[2].mean(), "report": report}
        (model_dir / "metrics.json").write_text(json.dumps(model_result, indent=2))
        with (model_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("class", "precision", "recall", "f1-score", "support"))
            for label in classes:
                values = report[label]
                writer.writerow((label, values["precision"], values["recall"],
                                 values["f1-score"], values["support"]))
        with (model_dir / "test_predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream); writer.writerow(("filename", "true_class", "predicted_class", "correct"))
            writer.writerows((file, classes[y], classes[p], y == p) for file, y, p in zip(filenames, y_true, y_pred))
        np.savetxt(model_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")
        display = ConfusionMatrixDisplay(matrix, display_labels=classes)
        fig, ax = plt.subplots(figsize=(18, 18)); display.plot(ax=ax, xticks_rotation="vertical", colorbar=False)
        fig.tight_layout(); fig.savefig(model_dir / "confusion_matrix.png", dpi=160); plt.close(fig)
        epochs = [item["epoch"] for item in history]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(epochs, [item["train_loss"] for item in history], label="train")
        axes[0].plot(epochs, [item["val_loss"] for item in history], label="validation")
        axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")
        axes[1].plot(epochs, [item["val_accuracy"] for item in history], label="validation accuracy")
        axes[1].set_title("Validation accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
        fig.tight_layout(); fig.savefig(model_dir / "learning_curves.png", dpi=160); plt.close(fig)
        summary["models"][name] = {key: model_result[key] for key in
                                   ("test_loss", "test_accuracy", "macro_precision", "macro_recall", "macro_f1")}
        print(f"{name} test accuracy={model_result['test_accuracy']:.4f}; macro F1={model_result['macro_f1']:.4f}", flush=True)
        del model, optimizer, scheduler

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (args.output / "model_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(("model", "test_accuracy", "macro_precision", "macro_recall", "macro_f1"))
        for name, values in summary["models"].items():
            writer.writerow((name, values["test_accuracy"], values["macro_precision"], values["macro_recall"], values["macro_f1"]))


if __name__ == "__main__":
    main()
