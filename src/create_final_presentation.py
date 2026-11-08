"""Create presentation slides from the completed full-data experiment."""

from __future__ import annotations

import csv
import json
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "plantvillage_full"
SPLIT = ROOT / "data" / "splits" / "plantvillage_all_modalities_audited"
MODALITIES = ("color", "grayscale", "segmented")
MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")
SIZE = (13.333, 7.5)
BLUE = "#17324d"


def title(ax, text: str):
    ax.axis("off")
    ax.text(.03, .94, text, fontsize=27, weight="bold", color=BLUE,
            va="top", transform=ax.transAxes)


def add_footer(fig):
    fig.text(.03, .025, "ITRI626 practical project • PlantVillage image classification",
             fontsize=8, color="#526273")


def final_metrics() -> pd.DataFrame:
    rows = []
    for modality in MODALITIES:
        for model in MODELS:
            metrics = json.loads((RESULTS / modality / model / "metrics.json").read_text())
            rows.append({"modality": modality, "model": model,
                         "test_accuracy": metrics["test_accuracy"],
                         "macro_f1": metrics["macro_f1"]})
    return pd.DataFrame(rows)


def main():
    metrics = final_metrics()
    counts = pd.read_csv(SPLIT / "class_counts.csv")
    totals = counts.groupby("modality")[["after_cleaning", "train", "val", "test"]].sum()
    output = ROOT / "docs" / "presentation_slides.pdf"

    with PdfPages(output) as pdf:
        fig = plt.figure(figsize=SIZE); fig.patch.set_facecolor("#edf4f8")
        fig.text(.08, .76, "Plant Leaf Disease\nClassification", fontsize=34,
                 weight="bold", color=BLUE)
        fig.text(.08, .48, "ITRI626 practical project • 38 classes • PlantVillage",
                 fontsize=19)
        fig.text(.08, .28, "Final full-data experiment: 100% training split • 10 epochs",
                 fontsize=16, color="#365d7a")
        fig.text(.08, .18, "Group members: [Insert names]", fontsize=14)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Problem and dataset")
        ax.text(.04, .75,
                "• Input: one plant-leaf image\n"
                "• Output: one of 38 crop-condition classes\n"
                "• Three representations: color, grayscale, and segmented\n"
                "• 14 crop species with healthy and disease categories\n"
                "• Goal: fairly compare three model families using identical splits",
                fontsize=18, va="top", linespacing=1.65, transform=ax.transAxes)
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Data preparation and fair evaluation")
        ax.text(.04, .77,
                "• Group-aware 70/15/15 train, validation, and test split\n"
                "• Related source-image groups remain in one partition\n"
                "• Seed 42; no source groups cross partitions\n"
                "• All models trained with 100% of each modality's training split\n"
                "• Validation and held-out test splits each used in full\n"
                "• Test evaluation occurred after training and checkpoint selection",
                fontsize=17, va="top", linespacing=1.6, transform=ax.transAxes)
        table_rows = [[m, *(f"{int(totals.loc[m, c]):,}" for c in ("after_cleaning", "train", "val", "test"))]
                      for m in MODALITIES]
        table = ax.table(cellText=table_rows,
                         colLabels=["Modality", "Clean images", "Train", "Validation", "Test"],
                         cellLoc="center", colLoc="center", bbox=[.05, .08, .9, .28])
        table.auto_set_font_size(False); table.set_fontsize(12)
        for (row, _), cell in table.get_celld().items():
            if row == 0: cell.set_facecolor("#e6edf3"); cell.set_text_props(weight="bold")
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Three model families")
        ax.text(.05, .75,
                "1. Custom CNN — trained from scratch\n"
                "2. ResNet-18 — ImageNet-pretrained and fine-tuned\n"
                "3. MobileNetV3 Small — ImageNet-pretrained and fine-tuned\n\n"
                "Shared setup: 64×64 RGB inputs, batch size 128, ten epochs,\n"
                "AdamW, class-weighted cross-entropy, and training-only flips/rotations.",
                fontsize=18, va="top", linespacing=1.7, transform=ax.transAxes)
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=SIZE)
        for ax, value, heading in zip(axes, ("test_accuracy", "macro_f1"),
                                      ("Final test accuracy", "Final macro F1")):
            pivot = metrics.pivot(index="model", columns="modality", values=value).loc[list(MODELS)]
            x = np.arange(len(MODELS)); width = .24
            for index, modality in enumerate(MODALITIES):
                ax.bar(x + (index - 1) * width, pivot[modality], width, label=modality)
            ax.set_xticks(x, [name.replace("_", " ") for name in MODELS], rotation=12)
            ax.set_ylim(0, 1); ax.set_title(heading, fontsize=19, color=BLUE)
            ax.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Score"); axes[1].legend(title="Representation")
        fig.suptitle("Held-out test results: all nine final runs", fontsize=25, weight="bold", color=BLUE, y=.98)
        fig.tight_layout(rect=[0, .05, 1, .92]); add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Final test-results table")
        table_rows = [[row.modality, row.model.replace("_", " "),
                       f"{row.test_accuracy:.4f}", f"{row.macro_f1:.4f}"]
                      for row in metrics.itertuples(index=False)]
        table = ax.table(cellText=table_rows,
                         colLabels=["Representation", "Model", "Test accuracy", "Macro F1"],
                         cellLoc="center", colLoc="center", bbox=[.12, .18, .76, .60])
        table.auto_set_font_size(False); table.set_fontsize(14)
        for (row, _), cell in table.get_celld().items():
            if row == 0: cell.set_facecolor("#e6edf3"); cell.set_text_props(weight="bold")
            elif row in (2, 5, 8): cell.set_facecolor("#edf6ed")
        ax.text(.12, .10, "ResNet-18 is the strongest model for all three representations.",
                fontsize=15, weight="bold", color="#245b38", transform=ax.transAxes)
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=SIZE)
        fig.text(.04, .95, "Training and validation curves", fontsize=27,
                 weight="bold", color=BLUE, va="top")
        for row, modality in enumerate(MODALITIES):
            for col, model in enumerate(MODELS):
                ax = fig.add_axes([.04 + col * .32, .68 - row * .29, .28, .20])
                ax.imshow(plt.imread(RESULTS / modality / model / "learning_curves.png")); ax.axis("off")
                if row == 0: ax.set_title(model.replace("_", " "), fontsize=9)
                if col == 0: fig.text(.005, .77 - row * .29, modality, fontsize=11,
                                      weight="bold", rotation=90, va="center")
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=SIZE)
        fig.suptitle("Final ResNet-18 test confusion matrices", fontsize=25,
                     weight="bold", color=BLUE, y=.98)
        for ax, modality in zip(axes, MODALITIES):
            ax.imshow(plt.imread(RESULTS / modality / "resnet18" / "confusion_matrix.png"))
            ax.set_title(modality, fontsize=16); ax.axis("off")
        fig.tight_layout(rect=[0, .05, 1, .92]); add_footer(fig); pdf.savefig(fig); plt.close(fig)

        prediction_path = RESULTS / "color" / "resnet18" / "test_predictions.csv"
        with prediction_path.open(newline="", encoding="utf-8") as stream:
            mistakes = Counter((row["true_class"], row["predicted_class"])
                             for row in csv.DictReader(stream) if row["correct"] == "False")
        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Important errors and interpretation")
        error_text = "\n".join(
            f"• {true.replace('___', ' / ')} → {predicted.replace('___', ' / ')}: {count} images"
            for (true, predicted), count in mistakes.most_common(5))
        ax.text(.04, .77, "Largest color ResNet-18 confusion pairs\n\n" + error_text,
                fontsize=15, va="top", linespacing=1.55, transform=ax.transAxes)
        ax.text(.04, .25,
                "Color and segmented images retain more disease-relevant visual information than grayscale.\n"
                "Plausible sources of error include similar visible symptoms, class imbalance, and the 64×64 input size.\n"
                "PlantVillage uses controlled backgrounds, so field-image performance may be lower.",
                fontsize=14, va="top", linespacing=1.55, transform=ax.transAxes)
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=SIZE)
        for ax, filename, heading in zip(
            axes, ("correct_final_examples.png", "incorrect_final_examples.png"),
            ("Correct final predictions", "Incorrect final predictions")):
            ax.imshow(plt.imread(RESULTS / "color" / "resnet18" / filename))
            ax.set_title(heading, fontsize=18, color=BLUE); ax.axis("off")
        fig.suptitle("Color ResNet-18 held-out test examples", fontsize=25, weight="bold", color=BLUE, y=.97)
        fig.tight_layout(rect=[0, .05, 1, .91]); add_footer(fig); pdf.savefig(fig); plt.close(fig)

        fig, ax = plt.subplots(figsize=SIZE); title(ax, "Conclusion and recommendation")
        ax.text(.04, .77,
                "• Full-data experiment: all training images, complete validation and test partitions, ten epochs\n"
                "• ResNet-18 is recommended: 97.78% color test accuracy and 0.9722 color macro F1\n"
                "• ResNet-18 also leads segmented (97.56%, 0.9708) and grayscale (92.65%, 0.9102)\n"
                "• Color is the strongest representation; grayscale loses useful disease and crop information\n"
                "• Limitations: controlled images, 64×64 resolution, folder-provided labels, and unconfirmed archive provenance\n"
                "• Next step: validate on independent field images and confirm the source licence",
                fontsize=16, va="top", linespacing=1.65, transform=ax.transAxes)
        add_footer(fig); pdf.savefig(fig); plt.close(fig)

    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
