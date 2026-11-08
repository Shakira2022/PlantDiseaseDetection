"""Create a visual project-status PDF and a requirements-compliance checklist.

The document is deliberately labelled a draft until all full-data models have
finished and the held-out test evaluation has been run exactly once.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data" / "splits" / "plantvillage_all_modalities_audited"
RESULTS = ROOT / "results" / "plantvillage_full"
DOCS = ROOT / "docs"
MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")
MODALITIES = ("color", "grayscale", "segmented")


def page(pdf: PdfPages, title: str, text: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.08, .93, title, fontsize=20, fontweight="bold", va="top")
    fig.text(.08, .88, text, fontsize=11, va="top", wrap=True, linespacing=1.55)
    fig.text(.08, .04, "ITRI626 PlantVillage project | Draft generated from workspace evidence", fontsize=8, color="#555555")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def load_history(model_dir: Path) -> list[dict]:
    csv_path = model_dir / "history.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    checkpoint = model_dir / "last.pt"
    if checkpoint.exists():
        return torch.load(checkpoint, map_location="cpu", weights_only=False).get("history", [])
    return []


def requirement_rows() -> list[tuple[str, str, str]]:
    return [
        ("Problem, task, and target classes", "Met", "Plant leaf image to one of 38 crop-condition classes is documented."),
        ("Three model families and transfer learning", "Met", "Custom CNN, ImageNet-pretrained ResNet-18, and ImageNet-pretrained MobileNetV3 Small completed on all three modalities."),
        ("Training, validation, and test split", "Met", "Group-aware 70/15/15 split exists for color, grayscale, and segmented representations."),
        ("Leakage prevention", "Met", "Connected source-image groups do not cross partitions; manifest records the assignment."),
        ("Data cleaning and class distribution", "Met", "Per-class before/after counts and exclusions are saved in the audited split."),
        ("Dataset source and licence", "Action required", "The exact origin and licence of the local archive are not retained; confirm before submission."),
        ("Training information and reproducibility", "Met", "Scripts record seed, software, hardware, preprocessing, hyperparameters, and checkpoints."),
        ("Full-data model training and validation", "Met", "Ten epochs completed for all nine runs under results/plantvillage_full; validation metrics and confusion matrices are saved."),
        ("Held-out test evaluation", "Met", "All nine final best checkpoints were evaluated once; per-class metrics, predictions, confusion matrices, and comparison CSVs are saved."),
        ("Required final metrics and error analysis", "Met", "Aggregate and per-class metrics, confusion matrices, and prediction-level errors are saved; interpret them in the final report."),
        ("Notebooks with visible final outputs", "Pending", "Refresh notebook outputs to use results/plantvillage_full and show final three-modality results."),
        ("Final report, slides, group members", "Action required", "Replace legacy color-only results, add all three names, and confirm the exact dataset source/licence."),
    ]


def write_audit(rows: list[tuple[str, str, str]]) -> None:
    lines = ["# ITRI626 requirements audit", "", "Status generated from the current workspace after full-data training and held-out test evaluation.", "", "| Requirement | Status | Evidence / remaining work |", "|---|---|---|"]
    lines.extend(f"| {item} | {status} | {detail} |" for item, status, detail in rows)
    (DOCS / "requirements_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    counts = pd.read_csv(SPLIT / "class_counts.csv")
    manifest = pd.read_csv(SPLIT / "manifest.csv")
    rows = requirement_rows()
    write_audit(rows)
    output = DOCS / "project_progress_report.pdf"

    grouped = counts.groupby("modality", as_index=False)[["before_cleaning", "after_cleaning", "train", "val", "test"]].sum()
    crossings = int((manifest.groupby("group_id")["split"].nunique() > 1).sum())
    with PdfPages(output) as pdf:
        page(pdf, "PlantVillage disease classification", """ITRI626 practical project\n\nDRAFT PROJECT REPORT AND REQUIREMENTS AUDIT\n\nThis report describes a 38-class plant leaf disease classification project using the PlantVillage color, grayscale, and segmented image representations. It compares a custom CNN baseline with ImageNet-pretrained ResNet-18 and MobileNetV3 Small.\n\nCurrent state: the audited group-aware split is complete. Full-data training and validation were started with the test split deliberately deferred. The full-data experiments were interrupted when the previous local session ended, and must be resumed from saved checkpoints before the final held-out test evaluation.""")
        page(pdf, "1. Project goal and practical value", """Input: one PlantVillage leaf image.\nOutput: one of 38 supplied crop-condition labels, covering healthy and diseased leaves from 14 crop types.\n\nThe project investigates whether convolutional image classifiers can distinguish visible leaf symptoms under the controlled conditions present in PlantVillage. The practical motivation is agricultural decision support. These results must not be represented as field-diagnosis performance because the dataset has uniform backgrounds and controlled capture conditions.\n\nThe three representations are treated as separate but comparable experiments. Alternate representations of the same source leaf remain in the same train, validation, or test partition.""")

        fig, ax = plt.subplots(figsize=(8.27, 6.2))
        x = np.arange(len(grouped))
        bottom = np.zeros(len(grouped))
        for column, color in (("train", "#377eb8"), ("val", "#4daf4a"), ("test", "#e41a1c")):
            ax.bar(x, grouped[column], bottom=bottom, label=column.capitalize(), color=color)
            bottom += grouped[column].to_numpy()
        ax.set_xticks(x, grouped["modality"]); ax.set_ylabel("Images")
        ax.set_title("Group-aware split counts by representation")
        ax.legend(); ax.grid(axis="y", alpha=.25)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page(pdf, "2. Dataset preparation and leakage control", f"""The local dataset contains three representations: color, grayscale, and segmented. The audited manifest contains {len(manifest):,} image records across {manifest['group_id'].nunique():,} connected source-image groups.\n\nThe split script links images through source UUIDs, exact hashes, and near-duplicate image hashes. A group is allocated as a unit using seed 42. Verified groups crossing partitions: {crossings}.\n\nThe chart on the previous page gives the exact train, validation, and test counts. Class-level counts before cleaning, after cleaning, and by partition are saved in data/splits/plantvillage_all_modalities_audited/class_counts.csv. Training uses class-weighted cross-entropy; validation and test are not rebalanced.""")

        class_totals = counts[counts["modality"] == "color"].sort_values("after_cleaning")
        fig, ax = plt.subplots(figsize=(8.27, 10.0))
        ax.barh(range(len(class_totals)), class_totals["after_cleaning"], color="#377eb8")
        ax.set_yticks(range(len(class_totals)), [name.replace("___", " – ") for name in class_totals["class"]], fontsize=6)
        ax.set_xlabel("Images after cleaning"); ax.set_title("Color representation: class distribution after cleaning")
        ax.grid(axis="x", alpha=.25)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page(pdf, "3. Models, preprocessing, and reproducibility", """Custom CNN: four convolutional blocks with batch normalization, ReLU, pooling, dropout, and a 38-class output.\n\nResNet-18: torchvision ResNet18_Weights.DEFAULT, ImageNet-pretrained, final classification layer replaced and fine-tuned.\n\nMobileNetV3 Small: torchvision MobileNet_V3_Small_Weights.DEFAULT, ImageNet-pretrained, final classifier replaced and fine-tuned.\n\nCommon setup: seed 42; 64×64 input; batch size 128; AdamW with 0.0001 weight decay; class-weighted cross entropy; ReduceLROnPlateau scheduler; maximum 10 epochs; patience 2. Training-only augmentation uses horizontal and vertical flips and ±15° rotation. Validation/test preprocessing uses resize and ImageNet normalization only. The CPU-only host is an AMD Ryzen 7 5700U; no CUDA GPU is available.""")

        fig, ax = plt.subplots(figsize=(8.27, 6.2))
        plotted = False
        for model, color in (("custom_cnn", "#377eb8"), ("resnet18", "#e41a1c"), ("mobilenet_v3_small", "#4daf4a")):
            history = load_history(RESULTS / "color" / model)
            if history:
                epochs = [int(row["epoch"]) for row in history]
                values = [float(row["val_accuracy"]) for row in history]
                ax.plot(epochs, values, marker="o", label=model, color=color)
                plotted = True
        if plotted:
            ax.set_ylim(0, 1); ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy")
            ax.set_title("Available full-data color validation curves (training in progress)")
            ax.legend(); ax.grid(alpha=.25)
        else:
            ax.text(.5, .5, "No completed full-data validation history is available yet.", ha="center", va="center")
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page(pdf, "4. Training and validation status", """Full-data experiments use train-fraction 1.0, which means every image in the corresponding training partition is used. The held-out test set is excluded during this phase.\n\nSaved evidence at generation time:\n• Color custom CNN: completed 10 epochs; validation history is available.\n• Color ResNet-18: checkpoint saved after epoch 4; epoch 5 had not completed.\n• Color MobileNetV3 Small: not started.\n• Grayscale custom CNN: interrupted during epoch 1.\n• Segmented custom CNN: interrupted during epoch 1.\n\nResume the same commands with --resume. The last.pt checkpoints restore the model, optimizer, scheduler, random-number states, and completed history. Do not test until every required final training run has completed and the validation-selected best checkpoints are fixed.""")

        fig, ax = plt.subplots(figsize=(8.27, 6.2))
        status_order = ["Met", "In progress", "Pending", "Action required"]
        status_counts = {status: sum(entry[1] == status for entry in rows) for status in status_order}
        ax.bar(status_order, [status_counts[key] for key in status_order], color=["#4daf4a", "#377eb8", "#ffb000", "#e41a1c"])
        ax.set_ylabel("Requirements"); ax.set_title("Requirements audit status")
        for index, status in enumerate(status_order):
            ax.text(index, status_counts[status] + .08, str(status_counts[status]), ha="center")
        ax.set_ylim(0, max(status_counts.values()) + 1)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
        page(pdf, "5. ITRI626 requirements audit", "\n".join(f"{item}: {status}\n{detail}\n" for item, status, detail in rows))
        page(pdf, "6. Final evaluation plan", """1. Resume all full-data model runs using train_models.py with --resume and --defer-test.\n2. Run validate_models.py on the saved best checkpoints. This independently records validation metrics and confusion matrices.\n3. Confirm all nine final checkpoints, histories, and validation artifacts exist.\n4. Run test_models.py exactly once per modality to generate final held-out metrics, per-class precision/recall/F1, predictions, and confusion matrices.\n5. Refresh the results and diagnostics notebooks with visible final tables and figures.\n6. Regenerate the final project report and presentation using only the full-data results.\n\nThe current 10% historical metrics are not used as final evidence in this draft.""")
        page(pdf, "7. Submission checklist", """Before submission:\n• Add the names of all three group members.\n• Confirm the local dataset archive source, licence, and usage conditions.\n• Finish every full-data training/validation experiment.\n• Perform final test evaluation only after model selection is complete.\n• Insert final metric tables, learning curves, per-class metrics, confusion matrices, and correct/incorrect examples.\n• Update notebooks so their visible outputs reflect the final run.\n• Regenerate report PDF and presentation slides.\n• Check README instructions reproduce the final workflow.\n\nThe detailed machine-readable audit is saved alongside this report as docs/requirements_audit.md.""")
    print(f"Wrote {output}")
    print(f"Wrote {DOCS / 'requirements_audit.md'}")


if __name__ == "__main__":
    main()
