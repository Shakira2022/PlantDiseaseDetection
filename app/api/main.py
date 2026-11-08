"""Local inference API for the final PlantVillage Color ResNet-18 model."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_cache"))

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.train_models import IMAGENET_MEAN, IMAGENET_STD, build_model
from src.train_feedback_model import (
    FEEDBACK,
    PLANTDOC,
    PLANTDOC_CLASS_MAP,
    OUTPUT as FEEDBACK_MODEL_DIR,
    confirmed_image_count,
    checkpoint_info,
    ingested_image_counts,
    original_split_counts,
    mapped_class_count,
    plantdoc_all_split_counts,
    plantdoc_image_counts,
    training_metrics_history,
    train_feedback_model,
)


MODEL_DIR = ROOT / "results" / "plantvillage_full" / "color" / "resnet18"
CONFIG_PATH = ROOT / "results" / "plantvillage_full" / "color" / "experiment_config.json"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
FEEDBACK_ROOT = ROOT / "data" / "user_feedback" / "confirmed"
TRAIN_STATE_PATH = ROOT / "results" / "plantvillage_feedback" / "training_state.json"
TRAIN_LOCK = threading.RLock()
STOP_REQUESTED = threading.Event()
TRAIN_STATE: dict = {"phase": "idle", "percent": 0, "message": "Ready to train with a selected dataset."}
API_VERSION = 2

app = FastAPI(title="LeafLens API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TrainingRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=10)
    dataset: str = "feedback"
    resume: bool = False


def friendly_label(label: str) -> tuple[str, str]:
    crop, condition = label.split("___", maxsplit=1)
    crop = crop.replace("_", " ").replace("(maize)", "maize")
    condition = condition.replace("_", " ")
    return crop, condition


def classes() -> list[str]:
    return json.loads(CONFIG_PATH.read_text())["classes"]


@lru_cache(maxsize=1)
def model_bundle():
    if not MODEL_DIR.joinpath("best.pt").exists() or not CONFIG_PATH.exists():
        raise RuntimeError("The final Color ResNet-18 checkpoint or experiment configuration is missing.")
    config = json.loads(CONFIG_PATH.read_text())
    class_names = config["classes"]
    model, _ = build_model("resnet18", len(class_names))
    tuned_checkpoint = FEEDBACK_MODEL_DIR / "best.pt"
    checkpoint_path = tuned_checkpoint if tuned_checkpoint.is_file() else MODEL_DIR / "best.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model, class_names, transform


@app.get("/api/health")
def health():
    checkpoint_path = FEEDBACK_MODEL_DIR / "best.pt" if (FEEDBACK_MODEL_DIR / "best.pt").is_file() else MODEL_DIR / "best.pt"
    plantdoc_train, plantdoc_test = plantdoc_image_counts()
    return {"status": "ready", "model": "Color ResNet-18", "checkpoint": str(checkpoint_path),
            "api_version": API_VERSION,
            "feedback_images": confirmed_image_count(), "plantdoc_train_images": plantdoc_train,
            "plantdoc_test_images": plantdoc_test,
            "plantdoc_classes": mapped_class_count(PLANTDOC / "train"),
            "plantdoc_split_counts": plantdoc_all_split_counts()}


def update_training_state(state: dict):
    global TRAIN_STATE
    if STOP_REQUESTED.is_set() and state.get("phase") in {
        "starting", "training", "validating", "evaluating_test", "checking_feedback", "checking_plantdoc"
    }:
        state = {**state, "phase": "stopping",
                 "message": "Stop requested. Waiting for a safe checkpoint boundary; uncheckpointed updates will be discarded."}
    with TRAIN_LOCK:
        TRAIN_STATE = {**TRAIN_STATE, **state, "updated_at": datetime.now(timezone.utc).isoformat()}
        TRAIN_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = TRAIN_STATE_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(TRAIN_STATE, indent=2))
        temporary.replace(TRAIN_STATE_PATH)


def run_feedback_training(epochs: int, dataset: str, resume: bool = False):
    global TRAIN_STATE
    update_training_state({"phase": "starting", "percent": 0, "dataset": dataset,
                           "resume": resume,
                           "message": (f"Resuming {dataset} training from the latest completed checkpoint."
                                       if resume else f"Preparing {dataset} training.")})
    try:
        outcome = train_feedback_model(epochs, update_training_state, dataset, resume, STOP_REQUESTED.is_set)
        model_bundle.cache_clear()
        update_training_state(outcome)
    except Exception as error:
        update_training_state({"phase": "failed", "message": str(error), "error": type(error).__name__})


@app.get("/api/training/status")
def training_status():
    original_train, validation_count, test_count = original_split_counts()
    plantdoc_train, plantdoc_test = plantdoc_image_counts()
    plantdoc_splits = plantdoc_all_split_counts()
    ingested_counts = ingested_image_counts()
    metrics_history = training_metrics_history()
    defaults = {
        "base_train_images": original_train,
        "train_images": original_train + confirmed_image_count(),
        "validation_images": validation_count,
        "test_images": test_count,
        "plantdoc_train_images": plantdoc_train,
        "plantdoc_test_images": plantdoc_test,
        "plantdoc_classes": mapped_class_count(PLANTDOC / "train"),
        "plantdoc_split_counts": plantdoc_splits,
        "feedback_ingested_images": ingested_counts["feedback"],
        "plantdoc_ingested_images": ingested_counts["plantdoc"],
        "api_version": API_VERSION,
        "metrics_history": metrics_history,
        "checkpoint_epochs": [int(row["epoch"]) for row in metrics_history if row.get("epoch") is not None],
        **checkpoint_info(),
    }
    if TRAIN_STATE_PATH.exists() and TRAIN_STATE.get("phase") == "idle":
        try:
            persisted = json.loads(TRAIN_STATE_PATH.read_text())
            if persisted.get("phase") in {"starting", "training", "validating", "evaluating_test", "checking_feedback", "checking_plantdoc", "stopping"}:
                persisted.update({"phase": "interrupted",
                                  "message": "The previous training process stopped. Resume from its latest completed-epoch checkpoint."})
            return {**defaults, **persisted,
                    "feedback_images": confirmed_image_count(),
                    "plantdoc_train_images": plantdoc_train,
                    "plantdoc_test_images": plantdoc_test,
                    "plantdoc_split_counts": plantdoc_splits,
                    "plantdoc_classes": mapped_class_count(PLANTDOC / "train"),
                    "feedback_ingested_images": ingested_counts["feedback"],
                    "plantdoc_ingested_images": ingested_counts["plantdoc"],
                    "api_version": API_VERSION, **checkpoint_info()}
        except (OSError, json.JSONDecodeError):
            pass
    return {**defaults, **TRAIN_STATE, "feedback_images": confirmed_image_count(),
            "plantdoc_train_images": plantdoc_train, "plantdoc_test_images": plantdoc_test,
            "plantdoc_split_counts": plantdoc_splits,
            "plantdoc_classes": mapped_class_count(PLANTDOC / "train"),
            "feedback_ingested_images": ingested_counts["feedback"],
            "plantdoc_ingested_images": ingested_counts["plantdoc"],
            "api_version": API_VERSION, **checkpoint_info()}


@app.post("/api/training/start")
def start_feedback_training(request: TrainingRequest):
    if request.dataset not in {"feedback", "plantdoc"}:
        raise HTTPException(status_code=400, detail="Choose feedback or PlantDoc as the training dataset.")
    plantdoc_train, plantdoc_test = plantdoc_image_counts()
    count = confirmed_image_count() if request.dataset == "feedback" else plantdoc_train
    saved_checkpoint = checkpoint_info()
    if count < 1 and not (request.resume and saved_checkpoint.get("can_resume")
                          and saved_checkpoint.get("checkpoint_dataset") == request.dataset):
        message = ("Save at least one confirmed image before training." if request.dataset == "feedback"
                   else "PlantDoc training images are missing. Extract the downloaded dataset first.")
        raise HTTPException(status_code=400, detail=message)
    if request.resume:
        if not saved_checkpoint.get("can_resume"):
            raise HTTPException(status_code=400, detail="No completed-epoch checkpoint is available to resume.")
        if saved_checkpoint.get("checkpoint_dataset") != request.dataset:
            raise HTTPException(status_code=400, detail="The latest checkpoint belongs to a different dataset. Select that dataset to resume or start a new run.")
    with TRAIN_LOCK:
        if TRAIN_STATE.get("phase") in {"starting", "training", "validating", "evaluating_test", "checking_feedback", "checking_plantdoc", "stopping"}:
            raise HTTPException(status_code=409, detail="Feedback training is already running.")
        STOP_REQUESTED.clear()
        starting_state = {"phase": "starting", "percent": 0, "dataset": request.dataset,
                          "message": (f"Queued resume for {request.dataset}." if request.resume
                                      else f"Queued {request.dataset} training."),
                          "resume": request.resume, "test_metrics": None,
                          "external_metrics": None, "feedback_metrics": None,
                          "source_images": count, "feedback_images": confirmed_image_count(),
                          "plantdoc_images": plantdoc_train, "epochs": request.epochs}
        if not request.resume:
            starting_state.update({"metrics_history": [], "checkpoint_epochs": [],
                                   "validation_accuracy": None, "validation_loss": None,
                                   "validation_confidence": None})
        update_training_state(starting_state)
        worker = threading.Thread(target=run_feedback_training,
                                  args=(request.epochs, request.dataset, request.resume), daemon=True)
        worker.start()
    return {"message": f"{request.dataset} training started.", "source_images": count,
            "dataset": request.dataset, "epochs": request.epochs}


@app.post("/api/training/stop")
def stop_feedback_training():
    with TRAIN_LOCK:
        if TRAIN_STATE.get("phase") not in {"starting", "training", "validating", "evaluating_test", "checking_feedback", "checking_plantdoc", "stopping"}:
            raise HTTPException(status_code=409, detail="No training run is active.")
        STOP_REQUESTED.set()
        update_training_state({"phase": "stopping",
                               "message": "Stop requested. Waiting for a safe checkpoint boundary; uncheckpointed updates will be discarded."})
    return {"message": "Stop requested. The last completed checkpoint will be kept."}


@app.get("/api/classes")
def class_list():
    return [{"label": label, "crop": friendly_label(label)[0], "condition": friendly_label(label)[1]}
            for label in classes()]


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), crop: str | None = Form(None)):
    if image.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, WebP, or BMP image.")
    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Images must be 10 MB or smaller.")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            image_rgb = source.convert("RGB")
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error

    model, classes, transform = model_bundle()
    with torch.inference_mode():
        logits = model(transform(image_rgb).unsqueeze(0))[0]
    if crop:
        allowed_indexes = [index for index, label in enumerate(classes) if friendly_label(label)[0] == crop]
        if not allowed_indexes:
            available_crops = sorted({friendly_label(label)[0] for label in classes})
            raise HTTPException(status_code=400, detail=f"Choose a crop from the available list: {', '.join(available_crops)}")
        allowed = torch.tensor(allowed_indexes, dtype=torch.long, device=logits.device)
        probabilities = torch.softmax(logits[allowed], dim=0)
        values, relative_indexes = torch.topk(probabilities, k=min(3, len(allowed_indexes)))
        indexes = allowed[relative_indexes]
    else:
        probabilities = torch.softmax(logits, dim=0)
        values, indexes = torch.topk(probabilities, k=min(3, len(classes)))
    crop_scope = crop
    predictions = []
    for value, index in zip(values.tolist(), indexes.tolist()):
        raw_label = classes[index]
        predicted_crop, condition = friendly_label(raw_label)
        predictions.append({
            "label": raw_label,
            "crop": predicted_crop,
            "condition": condition,
            "confidence": round(value * 100, 2),
            "is_healthy": "healthy" in condition.lower(),
        })
    return {"model": "Color ResNet-18", "crop_scope": crop_scope, "prediction": predictions[0], "top_predictions": predictions}


@app.post("/api/feedback")
async def save_feedback(
    image: UploadFile = File(...),
    verdict: str = Form(...),
    predicted_label: str = Form(...),
    actual_label: str | None = Form(None),
):
    """Store a user-confirmed image for a later, controlled retraining run."""
    labels = classes()
    if verdict not in {"correct", "wrong"}:
        raise HTTPException(status_code=400, detail="Feedback verdict must be correct or wrong.")
    if predicted_label not in labels:
        raise HTTPException(status_code=400, detail="The predicted class is not a known model class.")
    # Require a fully confirmed crop-condition class for both positive and
    # corrective feedback. Older clients may still omit actual_label when the
    # user confirms the prediction as correct.
    final_label = actual_label or (predicted_label if verdict == "correct" else None)
    if final_label not in labels:
        raise HTTPException(status_code=400, detail="Choose one of the 38 classes as the correct label.")
    verdict = "correct" if final_label == predicted_label else "wrong"
    if image.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, WebP, or BMP image.")
    payload = await image.read()
    if not payload or len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Feedback images must be between 1 byte and 10 MB.")
    try:
        with Image.open(io.BytesIO(payload)) as source:
            source.verify()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The feedback file is not a valid image.") from error

    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/bmp": ".bmp"}[image.content_type]
    item_id = uuid.uuid4().hex
    target = FEEDBACK_ROOT / final_label
    target.mkdir(parents=True, exist_ok=True)
    image_path = target / f"{item_id}{suffix}"
    image_path.write_bytes(payload)
    record = {
        "id": item_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict, "predicted_label": predicted_label,
        "confirmed_label": final_label, "image": str(image_path.relative_to(ROOT)),
    }
    (target / f"{item_id}.json").write_text(json.dumps(record, indent=2))
    return {"message": "Feedback saved for the next retraining run.", "confirmed_label": final_label}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
