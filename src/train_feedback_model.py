"""Fine-tune the current Color ResNet-18 with feedback or PlantDoc images."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.train_models import IMAGENET_MEAN, IMAGENET_STD, ImageFolderDataset, build_model, evaluate


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "splits" / "plantvillage_all_modalities_audited" / "color"
FEEDBACK = ROOT / "data" / "user_feedback" / "confirmed"
PLANTDOC = ROOT / "data" / "external" / "plantdoc" / "PlantDoc-Dataset-master"
BASE_MODEL = ROOT / "results" / "plantvillage_full" / "color" / "resnet18" / "best.pt"
BASE_CONFIG = ROOT / "results" / "plantvillage_full" / "color" / "experiment_config.json"
OUTPUT = ROOT / "results" / "plantvillage_feedback" / "resnet18"
CHECKPOINT_INFO = OUTPUT / "checkpoint_info.json"
INGESTION_LOG = OUTPUT / "ingested_images.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FeedbackDataset(Dataset):
    def __init__(self, root: Path, class_names: list[str], transform):
        self.transform = transform
        class_index = {name: index for index, name in enumerate(class_names)}
        self.samples = []
        for class_name in class_names:
            folder = root / class_name
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, class_index[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label, path.name


PLANTDOC_CLASS_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


class PlantDocDataset(Dataset):
    """Read PlantDoc's existing class folders and map matching labels to model classes."""

    def __init__(self, root: Path, class_names: list[str], transform):
        self.transform = transform
        class_index = {name: index for index, name in enumerate(class_names)}
        self.samples = []
        self.classes_present = set()
        for source_class, model_class in PLANTDOC_CLASS_MAP.items():
            folder = root / source_class
            if not folder.is_dir():
                continue
            label = class_index[model_class]
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, label))
                    self.classes_present.add(model_class)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label, path.name


def confirmed_image_count() -> int:
    return sum(1 for path in FEEDBACK.rglob("*")
               if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


@lru_cache(maxsize=2)
def plantdoc_split_paths() -> dict[str, Path]:
    splits = {"train": PLANTDOC / "train"}
    for name in ("val", "validation", "valid"):
        candidate = PLANTDOC / name
        if candidate.is_dir():
            splits["validation"] = candidate
            break
    if (PLANTDOC / "test").is_dir():
        splits["test"] = PLANTDOC / "test"
    return splits


def mapped_image_count(root: Path) -> int:
    return sum(1 for source_class in PLANTDOC_CLASS_MAP
               for path in (root / source_class).glob("*")
               if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def mapped_class_count(root: Path) -> int:
    return sum(1 for source_class in PLANTDOC_CLASS_MAP
               if any(path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                      for path in (root / source_class).glob("*")))


def plantdoc_image_counts() -> tuple[int, int]:
    splits = plantdoc_split_paths()
    return mapped_image_count(splits["train"]), mapped_image_count(splits["test"]) if "test" in splits else 0


@lru_cache(maxsize=1)
def plantdoc_all_split_counts() -> dict[str, int]:
    return {name: mapped_image_count(root) for name, root in plantdoc_split_paths().items()}


@lru_cache(maxsize=1)
def original_split_counts() -> tuple[int, int, int]:
    """Return cached image counts for the unchanged train, validation, and test splits."""
    def count(split: str) -> int:
        root = DATA / split
        return sum(1 for path in root.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    return count("train"), count("val"), count("test")


def evaluate_metrics(model, loader, loss_fn, device) -> dict:
    model.eval()
    loss_sum, seen, correct, confidence_sum = 0.0, 0, 0, 0.0
    targets, predictions = [], []
    with torch.inference_mode():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            loss_sum += loss_fn(logits, labels).item() * labels.size(0)
            seen += labels.size(0)
            correct += int((predicted == labels).sum().item())
            confidence_sum += float(confidence.sum().item())
            targets.extend(labels.cpu().tolist())
            predictions.extend(predicted.cpu().tolist())
    return {
        "loss": loss_sum / max(1, seen),
        "accuracy": correct / max(1, seen),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "mean_confidence": confidence_sum / max(1, seen),
        "images": seen,
    }


def checkpoint_info() -> dict:
    """Read small resume metadata without deserializing the model on every poll."""
    if CHECKPOINT_INFO.is_file():
        try:
            saved = json.loads(CHECKPOINT_INFO.read_text())
            if saved.get("dataset") is not None:
                return {"can_resume": bool(saved.get("available")),
                        "checkpoint_epoch": int(saved.get("epoch", 0)),
                        "checkpoint_dataset": saved.get("dataset"),
                        "checkpoint_path": saved.get("path")}
        except (OSError, json.JSONDecodeError):
            pass
    checkpoint_path = OUTPUT / "last.pt"
    if not checkpoint_path.is_file():
        return {"can_resume": False, "checkpoint_epoch": 0, "checkpoint_dataset": None,
                "checkpoint_path": None}
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        dataset = payload.get("dataset")
        if dataset is None and "feedback_images" in payload and "plantdoc_images" not in payload:
            dataset = "feedback"
        info = {"available": bool(payload.get("optimizer_state")),
                "epoch": int(payload.get("epoch", 0)), "dataset": dataset,
                "path": str(checkpoint_path), "saved_at": payload.get("created_at")}
        CHECKPOINT_INFO.parent.mkdir(parents=True, exist_ok=True)
        temporary_info = CHECKPOINT_INFO.with_suffix(".tmp")
        temporary_info.write_text(json.dumps(info, indent=2))
        os.replace(temporary_info, CHECKPOINT_INFO)
        return {"can_resume": info["available"] and dataset in {"feedback", "plantdoc"},
                "checkpoint_epoch": info["epoch"],
                "checkpoint_dataset": info["dataset"], "checkpoint_path": info["path"]}
    except (OSError, RuntimeError, ValueError, EOFError):
        return {"can_resume": False, "checkpoint_epoch": 0, "checkpoint_dataset": None,
                "checkpoint_path": None}


def training_metrics_history() -> list[dict]:
    history_path = OUTPUT / "history.csv"
    if not history_path.is_file():
        return []
    number_fields = {"epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "validation_loss", "validation_accuracy",
                     "validation_macro_f1", "validation_confidence", "external_validation_loss",
                     "external_validation_accuracy", "external_validation_macro_f1",
                     "external_validation_confidence", "selection_loss"}
    try:
        with history_path.open(encoding="utf-8", newline="") as stream:
            history = []
            for raw in csv.DictReader(stream):
                row = {key: (None if value == "" else float(value) if key in number_fields else value)
                       for key, value in raw.items()}
                row.setdefault("validation_loss", row.get("val_loss"))
                row.setdefault("validation_accuracy", row.get("val_accuracy"))
                row.setdefault("selection_loss", row.get("val_loss", row.get("validation_loss")))
                for field in ("train_accuracy", "validation_macro_f1", "validation_confidence",
                              "external_validation_loss", "external_validation_accuracy",
                              "external_validation_macro_f1", "external_validation_confidence"):
                    row.setdefault(field, None)
                history.append(row)
            return history
    except (OSError, ValueError):
        return []


def ingested_image_counts() -> dict[str, int]:
    counts = {"feedback": 0, "plantdoc": 0}
    if not INGESTION_LOG.is_file():
        return counts
    try:
        with INGESTION_LOG.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("dataset") in counts:
                    counts[row["dataset"]] += 1
    except OSError:
        pass
    return counts


def update_feedback_sidecar(source: Path, destination: Path, checkpoint_epoch: int) -> None:
    """Keep feedback metadata accurate after its image is integrated into training."""
    sidecar = source.with_suffix(".json")
    if not sidecar.is_file():
        return
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            return
        metadata.setdefault("source_image", str(source.relative_to(ROOT)))
        metadata["image"] = str(destination.relative_to(ROOT))
        metadata["training_checkpoint_epoch"] = checkpoint_epoch
        temporary = sidecar.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        os.replace(temporary, sidecar)
    except (OSError, json.JSONDecodeError):
        return


def move_samples_into_training_split(samples: list[tuple[Path, int]], class_names: list[str],
                                     dataset: str, checkpoint_epoch: int) -> dict[Path, Path]:
    """Ingest source images after a durable epoch checkpoint, preserving labels and avoiding overwrites."""
    moved: dict[Path, Path] = {}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "checkpoint_epoch", "source_path", "training_path", "class", "sha256", "ingested_at"]
    with INGESTION_LOG.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
            stream.flush()
        for source, label in samples:
            if not source.is_file():
                continue
            destination_dir = DATA / "train" / class_names[label]
            destination_dir.mkdir(parents=True, exist_ok=True)
            if source.parent.resolve() == destination_dir.resolve():
                continue
            destination = destination_dir / source.name
            suffix = 1
            while destination.exists():
                destination = destination_dir / f"{source.stem}__ingested_{suffix}{source.suffix}"
                suffix += 1
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            shutil.move(str(source), str(destination))
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                shutil.move(str(destination), str(source))
                raise IOError(f"Image verification failed while moving {source.name} into training.")
            if dataset == "feedback":
                update_feedback_sidecar(source, destination, checkpoint_epoch)
            moved[source] = destination
            writer.writerow({"dataset": dataset, "checkpoint_epoch": checkpoint_epoch,
                             "source_path": str(source.relative_to(ROOT)),
                             "training_path": str(destination.relative_to(ROOT)), "class": class_names[label],
                             "sha256": digest, "ingested_at": time.time()})
            stream.flush()
    return moved
def train_feedback_model(epochs: int, report: Callable[[dict], None], dataset: str = "feedback",
                         resume: bool = False, should_stop: Callable[[], bool] | None = None):
    if not BASE_MODEL.is_file() or not BASE_CONFIG.is_file():
        raise FileNotFoundError("The final Color ResNet-18 checkpoint is missing.")
    config = json.loads(BASE_CONFIG.read_text())
    class_names = config["classes"]
    eval_transform = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if dataset == "plantdoc":
        split_paths = plantdoc_split_paths()
        if "train" not in split_paths:
            raise FileNotFoundError("PlantDoc is missing its train folder. Extract the downloaded dataset first.")
        extra_data = PlantDocDataset(split_paths["train"], class_names, eval_transform)
        external_validation = (PlantDocDataset(split_paths["validation"], class_names, eval_transform)
                               if "validation" in split_paths else None)
        external_test = (PlantDocDataset(split_paths["test"], class_names, eval_transform)
                         if "test" in split_paths else None)
        if not len(extra_data) and not resume:
            raise ValueError("No PlantDoc images with labels matching this model were found.")
        if external_validation is not None and not len(external_validation):
            raise ValueError("PlantDoc has a validation folder, but it contains no matching images.")
        if external_test is not None and not len(external_test):
            raise ValueError("PlantDoc has a test folder, but it contains no matching images.")
        source_name = "PlantDoc"
    elif dataset == "feedback":
        extra_data = FeedbackDataset(FEEDBACK, class_names, eval_transform)
        external_validation = None
        external_test = None
        if not len(extra_data) and not resume:
            raise ValueError("No confirmed feedback images are available yet.")
        source_name = "confirmed feedback"
    else:
        raise ValueError(f"Unknown training dataset: {dataset}")

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    original_train = ImageFolderDataset(DATA / "train", class_names, train_transform)
    original_train.samples.extend(extra_data.samples)
    original_validation = ImageFolderDataset(DATA / "val", class_names, eval_transform)
    test_data = ImageFolderDataset(DATA / "test", class_names, eval_transform)
    train_counts = np.bincount([label for _, label in original_train.samples], minlength=len(class_names))
    weights = torch.tensor(train_counts.sum() / (len(class_names) * np.maximum(train_counts, 1)),
                           dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loader_args = {"batch_size": config["batch_size"], "num_workers": 0,
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(original_train, shuffle=True, **loader_args)
    original_val_loader = DataLoader(original_validation, shuffle=False, **loader_args)
    test_loader = DataLoader(test_data, shuffle=False, **loader_args)
    source_loader = DataLoader(extra_data, batch_size=128, shuffle=False)
    external_val_loader = (DataLoader(external_validation, batch_size=128, shuffle=False)
                           if external_validation is not None else None)
    external_test_loader = (DataLoader(external_test, batch_size=128, shuffle=False)
                            if external_test is not None else None)

    model, _ = build_model("resnet18", len(class_names))
    checkpoint_source = OUTPUT / "best.pt" if (OUTPUT / "best.pt").exists() else BASE_MODEL
    model.load_state_dict(torch.load(checkpoint_source, map_location="cpu", weights_only=True))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    best_val_loss = float("inf")
    history: list[dict] = []
    if resume:
        checkpoint_path = OUTPUT / "last.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError("There is no completed-epoch checkpoint to resume.")
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        saved_dataset = saved.get("dataset")
        if saved_dataset is None and "feedback_images" in saved and "plantdoc_images" not in saved:
            saved_dataset = "feedback"
        if saved_dataset != dataset:
            raise ValueError("The latest checkpoint belongs to a different dataset. Start a new run instead.")
        if not saved.get("optimizer_state") or "model_state" not in saved:
            raise ValueError("The saved file is not a resumable training checkpoint.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start_epoch = int(saved.get("epoch", 0)) + 1
        best_val_loss = float(saved.get("best_val_loss", saved.get("val_loss", float("inf"))))
        history = saved.get("history", [])
        if not history and (OUTPUT / "history.csv").is_file():
            numeric_fields = {"epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "validation_loss", "validation_accuracy",
                              "validation_macro_f1", "validation_confidence", "external_validation_loss",
                              "external_validation_accuracy", "external_validation_macro_f1",
                              "external_validation_confidence", "selection_loss"}
            for row in csv.DictReader((OUTPUT / "history.csv").open(encoding="utf-8")):
                history.append({key: (None if value == "" else float(value) if key in numeric_fields else value)
                                for key, value in row.items()})
        for row in history:
            row.setdefault("validation_loss", row.get("val_loss"))
            row.setdefault("validation_accuracy", row.get("val_accuracy"))
            row.setdefault("selection_loss", row.get("val_loss", row.get("validation_loss")))
            for field in ("train_accuracy", "validation_macro_f1", "validation_confidence",
                          "external_validation_loss", "external_validation_accuracy",
                          "external_validation_macro_f1", "external_validation_confidence"):
                row.setdefault(field, None)
    final_epoch = start_epoch + epochs - 1
    total_batches = len(train_loader)
    split_counts = plantdoc_all_split_counts() if dataset == "plantdoc" else {}
    validation_images = len(original_validation)
    test_images = len(test_data)

    report({"phase": "training", "message": f"Fine-tuning with {source_name} images.",
            "dataset": dataset, "source_images": len(extra_data),
            "source_classes": sorted(getattr(extra_data, "classes_present", set())),
            "feedback_images": len(extra_data) if dataset == "feedback" else confirmed_image_count(),
            "plantdoc_images": len(extra_data) if dataset == "plantdoc" else plantdoc_image_counts()[0],
            "plantdoc_split_counts": split_counts,
            "train_images": len(original_train),
            "validation_images": validation_images,
            "external_validation_images": len(external_validation) if external_validation is not None else 0,
            "test_images": test_images,
            "external_test_images": len(external_test) if external_test is not None else 0,
            "epochs": final_epoch, "epoch": start_epoch - 1, "batch": 0, "batches": total_batches,
            "resume": resume, "checkpoint_epoch": start_epoch - 1 if resume else 0,
            "checkpoint_epochs": [int(row["epoch"]) for row in history],
            "percent": 0, "checkpoint": str(OUTPUT / "last.pt") if resume else None,
            "metrics_history": history})

    def report_stopped(additional: dict | None = None) -> dict:
        saved_checkpoint = checkpoint_info()
        stopped = {"phase": "stopped", "message": "Stopped safely. Uncheckpointed updates were discarded; continue from the last completed epoch to resume.",
                   "dataset": dataset, "percent": 0, "checkpoint": saved_checkpoint.get("checkpoint_path"),
                   "checkpoint_epoch": saved_checkpoint.get("checkpoint_epoch", 0),
                   "checkpoint_epochs": [int(row["epoch"]) for row in history if row.get("epoch") is not None],
                   "metrics_history": history, "can_resume": saved_checkpoint.get("can_resume", False),
                   "checkpoint_dataset": saved_checkpoint.get("checkpoint_dataset")}
        if additional:
            stopped.update(additional)
        report(stopped)
        return stopped

    ingested_total = 0
    for epoch in range(start_epoch, final_epoch + 1):
        model.train()
        loss_sum, seen, correct = 0.0, 0, 0
        for batch_index, (images, labels, _) in enumerate(train_loader, start=1):
            if should_stop is not None and should_stop():
                return report_stopped()
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * labels.size(0); seen += labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_accuracy = correct / max(1, seen)
            running_loss = loss_sum / max(1, seen)
            report({"phase": "training", "message": f"Training epoch {epoch} of {final_epoch}.",
                    "dataset": dataset, "source_images": len(extra_data),
                    "feedback_images": len(extra_data) if dataset == "feedback" else confirmed_image_count(),
                    "plantdoc_images": len(extra_data) if dataset == "plantdoc" else plantdoc_image_counts()[0],
                    "plantdoc_split_counts": split_counts, "train_images": len(original_train),
                    "validation_images": validation_images,
                    "external_validation_images": len(external_validation) if external_validation is not None else 0,
                    "test_images": test_images,
                    "external_test_images": len(external_test) if external_test is not None else 0,
                    "epochs": final_epoch, "epoch": epoch, "batch": batch_index,
                    "batches": total_batches,
                    "percent": round(((epoch - start_epoch) + batch_index / total_batches) / epochs * 70),
                    "current_loss": float(loss.item()), "train_loss": running_loss,
                    "train_accuracy": running_accuracy,
                    "checkpoint": str(OUTPUT / "last.pt"), "metrics_history": history})
        train_loss = loss_sum / max(1, seen)
        train_accuracy = correct / max(1, seen)
        report({"phase": "validating", "message": "Validating on the original validation split.",
                "dataset": dataset, "epoch": epoch, "epochs": final_epoch,
                "percent": 70 + round(((epoch - start_epoch) + 0.5) / epochs * 5),
                "checkpoint": str(OUTPUT / "last.pt"), "train_loss": train_loss,
                "train_accuracy": train_accuracy, "metrics_history": history})
        original_val_metrics = evaluate_metrics(model, original_val_loader, loss_fn, device)
        external_val_metrics = None
        if external_val_loader is not None:
            report({"phase": "validating", "message": "Validating on PlantDoc's validation split.",
                    "dataset": dataset, "epoch": epoch, "epochs": final_epoch,
                    "percent": 75 + round(((epoch - start_epoch) + 0.75) / epochs * 5),
                    "checkpoint": str(OUTPUT / "last.pt"), "train_loss": train_loss,
                    "train_accuracy": train_accuracy, "metrics_history": history})
            external_val_metrics = evaluate_metrics(model, external_val_loader, loss_fn, device)
        selection_loss = original_val_metrics["loss"]
        if external_val_metrics is not None:
            selection_loss = (selection_loss + external_val_metrics["loss"]) / 2
        row = {
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "validation_loss": original_val_metrics["loss"],
            "validation_accuracy": original_val_metrics["accuracy"],
            "validation_macro_f1": original_val_metrics["macro_f1"],
            "validation_confidence": original_val_metrics["mean_confidence"],
            "external_validation_loss": (external_val_metrics["loss"] if external_val_metrics else None),
            "external_validation_accuracy": (external_val_metrics["accuracy"] if external_val_metrics else None),
            "external_validation_macro_f1": (external_val_metrics["macro_f1"] if external_val_metrics else None),
            "external_validation_confidence": (external_val_metrics["mean_confidence"] if external_val_metrics else None),
            "selection_loss": selection_loss,
        }
        history.append(row)
        checkpoint = {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "epoch": epoch, "epochs_requested": epochs, "train_loss": train_loss,
            "val_loss": selection_loss, "val_accuracy": original_val_metrics["accuracy"],
            "best_val_loss": best_val_loss,
            "base_checkpoint": str(checkpoint_source),
            "dataset": dataset, "source_images": len(extra_data), "history": history,
            "created_at": time.time(),
        }
        if selection_loss < best_val_loss:
            best_val_loss = selection_loss
            torch.save(model.state_dict(), OUTPUT / "best.pt")
        checkpoint["best_val_loss"] = best_val_loss
        temporary_checkpoint = OUTPUT / "last.pt.tmp"
        torch.save(checkpoint, temporary_checkpoint)
        os.replace(temporary_checkpoint, OUTPUT / "last.pt")
        info = {"available": True, "epoch": epoch, "dataset": dataset,
                "path": str(OUTPUT / "last.pt"), "saved_at": checkpoint["created_at"]}
        temporary_info = CHECKPOINT_INFO.with_suffix(".tmp")
        temporary_info.write_text(json.dumps(info, indent=2))
        os.replace(temporary_info, CHECKPOINT_INFO)
        with (OUTPUT / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0].keys())
            writer.writeheader(); writer.writerows(history)
        report({"phase": "training", "message": f"Checkpoint saved after epoch {epoch}.",
                "dataset": dataset, "source_images": len(extra_data),
                "feedback_images": len(extra_data) if dataset == "feedback" else confirmed_image_count(),
                "plantdoc_images": len(extra_data) if dataset == "plantdoc" else plantdoc_image_counts()[0],
                "plantdoc_split_counts": split_counts,
                "train_images": len(original_train),
                "validation_images": validation_images,
                "external_validation_images": len(external_validation) if external_validation is not None else 0,
                "test_images": test_images,
                "external_test_images": len(external_test) if external_test is not None else 0,
                "epochs": final_epoch, "epoch": epoch, "batch": total_batches,
                "batches": total_batches,
                "percent": 80 + round((epoch - start_epoch + 1) / epochs * 5),
                "checkpoint": str(OUTPUT / "last.pt"), "train_loss": train_loss,
                "checkpoint_epoch": epoch,
                "checkpoint_epochs": [int(row["epoch"]) for row in history],
                "train_accuracy": train_accuracy,
                "validation_accuracy": original_val_metrics["accuracy"],
                "validation_loss": original_val_metrics["loss"],
                "validation_confidence": original_val_metrics["mean_confidence"],
                "external_validation_metrics": external_val_metrics,
                "selection_loss": selection_loss, "metrics_history": history})
        moved_samples = move_samples_into_training_split(extra_data.samples, class_names, dataset, epoch)
        ingested_total += len(moved_samples)
        if moved_samples:
            original_train.samples = [(moved_samples.get(path, path), label)
                                      for path, label in original_train.samples]
            extra_data.samples = [(moved_samples.get(path, path), label)
                                  for path, label in extra_data.samples]
            original_split_counts.cache_clear()
            if dataset == "plantdoc":
                plantdoc_all_split_counts.cache_clear()
                split_counts = plantdoc_all_split_counts()
            report({"phase": "training", "message": f"Checkpoint saved; moved {len(moved_samples)} source images into the training split.",
                    "dataset": dataset, "epoch": epoch, "epochs": final_epoch,
                    "checkpoint": str(OUTPUT / "last.pt"), "checkpoint_epoch": epoch,
                    "checkpoint_epochs": [int(row["epoch"]) for row in history],
                    "ingested_images": len(moved_samples), "train_images": len(original_train),
                    "plantdoc_images": plantdoc_image_counts()[0],
                    "plantdoc_split_counts": split_counts, "metrics_history": history})
        if should_stop is not None and should_stop():
            return report_stopped()

    # Reconcile any source images still left outside the project training split
    # after the final durable epoch checkpoint. This is idempotent: samples
    # already moved after earlier epoch checkpoints are skipped.
    final_moved = move_samples_into_training_split(extra_data.samples, class_names, dataset, final_epoch)
    if final_moved:
        ingested_total += len(final_moved)
        original_train.samples = [(final_moved.get(path, path), label)
                                  for path, label in original_train.samples]
        extra_data.samples = [(final_moved.get(path, path), label)
                              for path, label in extra_data.samples]
        original_split_counts.cache_clear()
        if dataset == "plantdoc":
            plantdoc_all_split_counts.cache_clear()
            split_counts = plantdoc_all_split_counts()
        report({"phase": "training", "message": f"Final checkpoint saved; moved {len(final_moved)} remaining source images into the training split.",
                "dataset": dataset, "epoch": final_epoch, "epochs": final_epoch,
                "checkpoint": str(OUTPUT / "last.pt"), "checkpoint_epoch": final_epoch,
                "checkpoint_epochs": [int(row["epoch"]) for row in history],
                "ingested_images": ingested_total, "train_images": len(original_train),
                "plantdoc_images": plantdoc_image_counts()[0],
                "plantdoc_split_counts": split_counts, "metrics_history": history})

    model.load_state_dict(torch.load(OUTPUT / "best.pt", map_location=device, weights_only=True))
    report({"phase": "evaluating_test", "message": "Testing on the original held-out split.",
            "dataset": dataset, "source_images": len(extra_data),
            "feedback_images": len(extra_data) if dataset == "feedback" else confirmed_image_count(),
            "plantdoc_images": len(extra_data) if dataset == "plantdoc" else plantdoc_image_counts()[0],
            "train_images": len(original_train),
            "validation_images": validation_images, "test_images": test_images,
            "external_test_images": len(external_test) if external_test is not None else 0,
            "epochs": final_epoch, "epoch": final_epoch, "batch": 0, "batches": 1,
            "percent": 88, "checkpoint": str(OUTPUT / "best.pt"), "metrics_history": history})
    original_test_metrics = evaluate_metrics(model, test_loader, loss_fn, device)
    test_metrics = {
        "test_accuracy": original_test_metrics["accuracy"],
        "test_macro_f1": original_test_metrics["macro_f1"],
        "test_loss": original_test_metrics["loss"],
        "mean_confidence": original_test_metrics["mean_confidence"],
        "images": original_test_metrics["images"],
    }
    report({"phase": "evaluating_test", "message": "Original held-out test evaluation complete.",
            "dataset": dataset, "epoch": final_epoch, "epochs": final_epoch,
            "percent": 92 if external_test_loader is not None else 96,
            "checkpoint": str(OUTPUT / "best.pt"), "test_metrics": test_metrics,
            "metrics_history": history})
    if should_stop is not None and should_stop():
        return report_stopped({"test_metrics": test_metrics})

    feedback_metrics = None
    external_metrics = None
    if dataset == "feedback" and len(extra_data):
        report({"phase": "checking_feedback", "message": "Checking confirmed images used for training.",
                "dataset": dataset, "source_images": len(extra_data),
                "feedback_images": len(extra_data), "plantdoc_images": plantdoc_image_counts()[0],
                "train_images": len(original_train), "validation_images": validation_images,
                "test_images": len(test_data), "epochs": final_epoch, "epoch": final_epoch,
                "batch": 0, "batches": 1, "percent": 92,
                "checkpoint": str(OUTPUT / "best.pt"), "metrics_history": history})
        _, source_true, source_pred, source_filenames = evaluate(model, source_loader, loss_fn, device)
        source_results = []
        for filename, actual, predicted in zip(source_filenames, source_true.tolist(), source_pred.tolist()):
            source_results.append({"filename": filename, "confirmed_label": class_names[actual],
                                   "predicted_label": class_names[predicted],
                                   "correct": bool(actual == predicted)})
        source_confidence = evaluate_metrics(model, source_loader, loss_fn, device)["mean_confidence"]
        feedback_metrics = {"fit_accuracy": float(accuracy_score(source_true, source_pred)),
                            "correct": int(sum(row["correct"] for row in source_results)),
                            "total": len(source_results), "mean_confidence": source_confidence,
                            "results": source_results}
        (OUTPUT / "feedback_fit_metrics.json").write_text(json.dumps(feedback_metrics, indent=2))
    elif dataset == "plantdoc":
        external_metrics = None
        if external_test_loader is not None:
            report({"phase": "checking_plantdoc", "message": "Testing on PlantDoc's held-out split.",
                "dataset": dataset, "source_images": len(extra_data),
                "feedback_images": confirmed_image_count(), "plantdoc_images": len(extra_data),
                "train_images": len(original_train), "validation_images": validation_images,
                "test_images": len(test_data), "external_test_images": len(external_test),
                "epochs": final_epoch, "epoch": final_epoch, "batch": 0, "batches": 1,
                "percent": 94, "checkpoint": str(OUTPUT / "best.pt"), "metrics_history": history})
            measured = evaluate_metrics(model, external_test_loader, loss_fn, device)
            external_metrics = {
                "accuracy": measured["accuracy"], "macro_f1": measured["macro_f1"],
                "loss": measured["loss"], "mean_confidence": measured["mean_confidence"],
                "images": measured["images"], "classes": len(external_test.classes_present),
            }
            report({"phase": "checking_plantdoc", "message": "PlantDoc held-out test evaluation complete.",
                    "dataset": dataset, "epoch": final_epoch, "epochs": final_epoch,
                    "percent": 98, "checkpoint": str(OUTPUT / "best.pt"),
                    "test_metrics": test_metrics, "external_metrics": external_metrics,
                    "metrics_history": history})
            if should_stop is not None and should_stop():
                return report_stopped({"test_metrics": test_metrics, "external_metrics": external_metrics})
            (OUTPUT / "plantdoc_test_metrics.json").write_text(json.dumps(external_metrics, indent=2))
    (OUTPUT / "heldout_test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    result = {"phase": "complete", "message": "Fine-tuning and evaluation finished.",
              "dataset": dataset, "source_images": len(extra_data),
              "source_classes": sorted(getattr(extra_data, "classes_present", set())),
              "feedback_images": len(extra_data) if dataset == "feedback" else confirmed_image_count(),
              "plantdoc_images": len(extra_data) if dataset == "plantdoc" else plantdoc_image_counts()[0],
              "train_images": len(original_train),
              "validation_images": validation_images,
              "external_validation_images": len(external_validation) if external_validation is not None else 0,
              "external_validation_metrics": external_val_metrics,
              "test_images": test_images,
              "external_test_images": len(external_test) if external_test is not None else 0,
              "epochs": final_epoch, "epoch": final_epoch, "batch": total_batches,
              "batches": total_batches, "percent": 100,
              "checkpoint": str(OUTPUT / "best.pt"),
              "ingested_images": ingested_total,
              "test_metrics": test_metrics, "feedback_metrics": feedback_metrics,
              "original_validation_metrics": original_val_metrics,
              "external_metrics": external_metrics, "metrics_history": history,
              "plantdoc_split_counts": split_counts,
              "checkpoint_epoch": final_epoch,
              "checkpoint_epochs": [int(row["epoch"]) for row in history]}
    report(result)
    return result
