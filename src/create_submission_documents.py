"""Build the final printable project report and presentation PDFs."""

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
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "plantvillage"
SPLIT = ROOT / "data" / "legacy_splits" / "plantvillage_color_audited"
PAGE = (8.27, 11.69)


def read_json(path):
    return json.loads(path.read_text())


def draw_text_page(pdf, title, paragraphs, subtitle=None):
    fig = plt.figure(figsize=PAGE)
    fig.text(.08, .95, title, fontsize=19, weight="bold", va="top", color="#17324d")
    y = .90
    if subtitle:
        fig.text(.08, y, subtitle, fontsize=10, style="italic", va="top")
        y -= .035
    for paragraph in paragraphs:
        if not paragraph:
            y -= .02
            continue
        lines = textwrap.wrap(paragraph, width=103, break_long_words=True, break_on_hyphens=False)
        for line in lines:
            fig.text(.08, y, line, fontsize=9.2, va="top", color="#202a34")
            y -= .020
        y -= .012
    fig.text(.08, .035, "ITRI626 practical project • PlantVillage image classification", fontsize=8, color="#526273")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def draw_table_page(pdf, title, columns, rows, fontsize=6.3):
    fig, ax = plt.subplots(figsize=PAGE)
    fig.subplots_adjust(left=.06, right=.96, top=.91, bottom=.06)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=17, weight="bold", color="#17324d", pad=18)
    widths = ([.40] + [.075] * 8) if len(columns) == 9 else ([.55] + [.09] * 5) if len(columns) == 6 else None
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="left", colLoc="left",
                     colWidths=widths, loc="upper center")
    table.auto_set_font_size(False); table.set_fontsize(fontsize); table.scale(1, 1.6)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#afbdc9")
        if r == 0:
            cell.set_facecolor("#e6edf3"); cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f6f8fa")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def draw_image_page(pdf, title, image_path, caption, max_height=7.8):
    image = Image.open(image_path).convert("RGB")
    fig = plt.figure(figsize=PAGE)
    fig.text(.07, .96, title, fontsize=18, weight="bold", va="top", color="#17324d")
    ax = fig.add_axes([.06, .12, .88, .78])
    ax.imshow(image); ax.axis("off")
    fig.text(.07, .055, caption, fontsize=8.7, va="bottom", wrap=True)
    pdf.savefig(fig); plt.close(fig)


def draw_results_page(pdf, comparison, paragraphs):
    fig = plt.figure(figsize=PAGE)
    fig.text(.08, .95, "9. Held-out test results", fontsize=19, weight="bold", va="top", color="#17324d")
    ax = fig.add_axes([.08, .70, .84, .19]); ax.axis("off")
    rows = [[r["model"], *(f"{float(r[k]):.3f}" for k in
             ("test_accuracy", "macro_precision", "macro_recall", "macro_f1"))] for r in comparison]
    table = ax.table(cellText=rows, colLabels=["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1"],
                     cellLoc="left", colLoc="left", loc="upper center")
    table.auto_set_font_size(False); table.set_fontsize(8.3); table.scale(1, 1.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#afbdc9")
        if r == 0: cell.set_facecolor("#e6edf3"); cell.set_text_props(weight="bold")
    y = .65
    for paragraph in paragraphs:
        for line in textwrap.wrap(paragraph, width=103, break_long_words=True, break_on_hyphens=False):
            fig.text(.08, y, line, fontsize=9.2, va="top", color="#202a34"); y -= .020
        y -= .013
    fig.text(.08, .035, "ITRI626 practical project • PlantVillage image classification", fontsize=8, color="#526273")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def draw_curves_page(pdf):
    fig = plt.figure(figsize=PAGE)
    fig.text(.07, .96, "10. Training and validation curves", fontsize=18, weight="bold", va="top", color="#17324d")
    for i, model in enumerate(("custom_cnn", "resnet18", "mobilenet_v3_small")):
        fig.text(.08, .88 - i * .285, model.replace("_", " "), fontsize=10, weight="bold")
        ax = fig.add_axes([.08, .69 - i * .285, .84, .18])
        ax.imshow(plt.imread(RESULTS / model / "learning_curves.png")); ax.axis("off")
    fig.text(.08, .035, "ITRI626 practical project • PlantVillage image classification", fontsize=8, color="#526273")
    pdf.savefig(fig); plt.close(fig)


def draw_analysis_page(pdf, high, low, confusion_pairs):
    fig = plt.figure(figsize=PAGE)
    fig.text(.07, .96, "11. Per-class results and confusion matrix", fontsize=17, weight="bold", va="top", color="#17324d")
    ax = fig.add_axes([.05, .42, .53, .47])
    ax.imshow(plt.imread(RESULTS / "resnet18" / "confusion_matrix.png")); ax.axis("off")
    text = [f"Strongest class: {high[0]} (F1 {high[1]['f1-score']:.3f})",
            f"Weakest class: {low[0]} (F1 {low[1]['f1-score']:.3f})", "", "Largest errors:"]
    text += [f"{true} → {pred}: {n}" for (true, pred), n in confusion_pairs.most_common(6)]
    text += ["", "Per-class precision, recall, and F1 for all models are in each model's metrics.json. The complete ResNet-18 table is per_class_metrics.csv.",
             "Similar visible symptoms, 64×64 resizing, class imbalance, and the small training subset may contribute. These are plausible explanations, not verified diagnoses of the errors."]
    y = .85
    for paragraph in text:
        for line in textwrap.wrap(paragraph, width=48, break_long_words=True, break_on_hyphens=False) or [""]:
            fig.text(.62, y, line, fontsize=8.4, va="top", color="#202a34"); y -= .023
        y -= .012
    fig.text(.07, .035, "ITRI626 practical project • PlantVillage image classification", fontsize=8, color="#526273")
    pdf.savefig(fig); plt.close(fig)


def main():
    config = read_json(RESULTS / "experiment_config.json")
    summary = read_json(RESULTS / "summary.json")
    with (SPLIT / "class_counts.csv").open(newline="", encoding="utf-8") as stream:
        class_counts = list(csv.DictReader(stream))
    with (RESULTS / "model_comparison.csv").open(newline="", encoding="utf-8") as stream:
        comparison = list(csv.DictReader(stream))
    with (RESULTS / "resnet18" / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        prediction_rows = list(csv.DictReader(stream))
    confusion_pairs = Counter((r["true_class"], r["predicted_class"]) for r in prediction_rows if r["correct"] == "False")
    total = sum(int(row["before_cleaning"]) for row in class_counts)
    after = sum(int(row["after_cleaning"]) for row in class_counts)
    small = min(class_counts, key=lambda row: int(row["after_cleaning"]))
    large = max(class_counts, key=lambda row: int(row["after_cleaning"]))
    resnet = read_json(RESULTS / "resnet18" / "metrics.json")
    perclass = [(label, val) for label, val in resnet["report"].items()
                if isinstance(val, dict) and "f1-score" in val and label not in ("macro avg", "weighted avg")]
    high = max(perclass, key=lambda x: x[1]["f1-score"])
    low = min(perclass, key=lambda x: x[1]["f1-score"])

    report_path = ROOT / "docs" / "project_report.pdf"
    report_path.parent.mkdir(exist_ok=True)
    with PdfPages(report_path) as pdf:
        draw_text_page(pdf, "Plant Leaf Disease Classification with Deep Learning", [
            "ITRI626 Practical Project | 19 October 2026",
            "Group members: [Insert the names of all three members before submission]",
            "",
            "ABSTRACT",
            f"We compare three image-classification families on 38 PlantVillage crop and health-condition classes: a custom CNN, ImageNet-pretrained ResNet-18, and ImageNet-pretrained MobileNetV3 Small. From {total:,} color images, we removed 21 byte-identical files and made a group-aware, seeded 70/15/15 train/validation/test split. The CPU-only run used a 10% class-stratified training sample ({config['counts']['train_used']:,} images), complete validation and test sets, 64×64 inputs, and five epochs. ResNet-18 performed best at {summary['models']['resnet18']['test_accuracy']:.1%} test accuracy and {summary['models']['resnet18']['macro_f1']:.3f} macro F1. These results are preliminary and apply to controlled-background images; they do not establish field performance.",
            "",
            "Project scope: classify each input leaf image into one folder-defined crop/disease class. This is an academic benchmark, not a deployable diagnostic system.",
        ])
        draw_text_page(pdf, "1. Introduction and problem definition", [
            "Plant disease can reduce crop yield and quality. The project asks whether a leaf photograph can be assigned to one of the dataset's 38 crop-condition categories. Each input is an RGB image and each output is one class combining crop and health/disease status.",
            "The project compares a compact CNN trained from scratch against two distinct pretrained CNN families. The intended scientific value is a reproducible comparison of classification models on a public agricultural image dataset. The intended practical value is an exploratory baseline that may support future plant-health decision tools.",
            "The task has important limits: the images were collected under controlled conditions, class labels come from the source folders, and the local labels were not reviewed by a plant pathologist. Results must not be generalized to field use without external evaluation.",
        ])
        draw_text_page(pdf, "2. Dataset source, classes, and usage conditions", [
            "The workspace contains the PlantVillage color image set with 38 class directories. The grayscale and segmented representations were excluded to keep one image representation in the experiment. The classes combine 14 crop species with healthy or disease conditions.",
            "Dataset attribution: D. P. Hughes and M. Salathé (2015), An open access repository of images on plant health to enable the development of mobile disease diagnostics; and S. P. Mohanty, D. P. Hughes, and M. Salathé (2016), Using Deep Learning for Image-Based Plant Disease Detection, Frontiers in Plant Science 7, 1419, doi:10.3389/fpls.2016.01419. Source repository: github.com/spMohanty/PlantVillage-Dataset.",
            "The local archive did not retain its download URL, version, or licence file. The Kaggle PlantVillage listing currently states CC BY-NC-SA 4.0, while other mirrors list different terms. We cannot confirm that this precise local copy came from that listing. Confirm the original source and licence before redistribution, including attribution, non-commercial restrictions, and share-alike terms. Coursework use is documented here with this unresolved provenance caveat.",
            "Labels are the provided folder names, checked for a consistent one-folder/one-class structure and preserved without automatic correction. No expert relabelling was available. No personal or sensitive data are included.",
        ])
        draw_text_page(pdf, "3. Cleaning, imbalance, and leakage prevention", [
            f"There were {total:,} color image files before cleaning. The preparation script decoded images while generating visual hashes. It found and excluded {total-after} byte-identical duplicate files and found no unreadable files. No irrelevant or uncertain-label samples were flagged automatically. The file-level exclusion record is excluded_files.csv.",
            f"Class counts after cleaning range from {small['after_cleaning']} ({small['class']}) to {large['after_cleaning']} ({large['class']}), a {int(large['after_cleaning'])/int(small['after_cleaning']):.1f}:1 ratio. This imbalance is addressed during training with class-weighted cross-entropy. Validation and test distributions remain unchanged.",
            "To reduce leakage, the preparation script uses only color images and connects files sharing a PlantVillage filename UUID, an identical SHA-256 digest, or a difference-hash Hamming distance of at most four. A whole connected group is allocated to one split. The seeded allocator aims for class-aware 70/15/15 totals. The manifest records paths, class, group, split, UUID, and SHA-256.",
            "UUID and content hashes catch exact identity and the difference hash catches many near duplicates. The perceptual threshold is a heuristic and may miss semantic related-image pairs or group visually similar but unrelated leaves. The study reports this limitation rather than claiming perfect semantic de-duplication.",
        ])
        draw_text_page(pdf, "4. Split design and counts", [
            f"Seed: {config['seed']}. Target proportions: 70% training, 15% validation, 15% test. After cleaning, {after:,} images were partitioned into {config['counts']['train_available']:,} train, {config['counts']['val']:,} validation, and {config['counts']['test']:,} test images.",
            "The split is group-aware rather than a random image-only split. All models use exactly the same training, validation, and test files. The validation split guides checkpoint selection and early stopping. The test set is held out for the final comparison only.",
            "The class distribution table on the next pages gives counts before and after cleaning and exact counts in all three partitions. The training models use a fixed, seeded 10% class-stratified subset of the training partition because training on all images was impractical on the available CPU. Validation and test use their complete splits.",
        ])
        table_rows = []
        for r in class_counts:
            metrics = resnet["report"][r["class"]]
            table_rows.append([textwrap.fill(r["class"].replace("___", " ").replace("_", " "), 20),
                               r["before_cleaning"], r["after_cleaning"], r["train"], r["val"], r["test"],
                               f"{metrics['precision']:.2f}", f"{metrics['recall']:.2f}", f"{metrics['f1-score']:.2f}"])
        table_columns = ["Class", "Before", "After", "Train", "Val", "Test", "R Prec", "R Recall", "R F1"]
        draw_table_page(pdf, "Appendix A. Per-class counts and ResNet-18 metrics (1–19)",
                        table_columns, table_rows[:19], 5.8)
        draw_table_page(pdf, "Appendix A. Per-class counts and ResNet-18 metrics (20–38)",
                        table_columns, table_rows[19:], 5.8)
        draw_image_page(pdf, "5. Representative images from all classes",
                        RESULTS / "representative_examples.png",
                        "Figure 1. One deterministic training image per class. These centered leaves on plain backgrounds are representative of the controlled PlantVillage image setting.")
        draw_text_page(pdf, "6. Preprocessing, augmentation, and models", [
            f"Images were converted to RGB, resized to {config['image_size']}×{config['image_size']}, converted to tensors, and normalized with ImageNet channel means [0.485, 0.456, 0.406] and standard deviations [0.229, 0.224, 0.225]. Validation and test receive only resizing and normalization.",
            "Training-only augmentation uses horizontal flips, vertical flips, and rotations up to ±15 degrees. Leaves may be photographed in varied orientations, so these transformations preserve the class meaning. No augmentation is applied during validation or testing.",
            "The 64×64 input size is a compute-driven compromise. It reduces CPU training time, but can erase small disease lesions and limits comparison with models usually evaluated at 224×224. A GPU rerun with higher resolution is recommended.",
            "Custom CNN: four convolutional blocks with batch normalization, ReLU, max pooling, adaptive average pooling, dropout, and a 38-output classifier. It is trained from random initialization and serves as the baseline.",
            "ResNet-18: residual convolutional network with torchvision ResNet18_Weights.DEFAULT (ImageNet-1K V1); the final fully connected layer was replaced with 38 outputs and all parameters fine-tuned.",
            "MobileNetV3 Small: mobile inverted-bottleneck network with torchvision MobileNet_V3_Small_Weights.DEFAULT (ImageNet-1K V1); the final classifier layer was replaced with 38 outputs and all parameters fine-tuned.",
            "The pretrained weights come from official torchvision releases. The custom CNN, residual network, and mobile network are three meaningfully different model families. Two of the three use transfer learning.",
        ])
        draw_table_page(pdf, "8. Experimental setup and reproducibility", ["Setting", "Value"], [
            ["Seed", "42"], ["Available / used training images", f"{config['counts']['train_available']} / {config['counts']['train_used']} (10% class-stratified)"],
            ["Validation / test images", f"{config['counts']['val']} / {config['counts']['test']} (full splits)"],
            ["Input / batch / accumulation", "RGB 64×64 / 128 / 1 (none)"],
            ["Epochs / early stop", "5 maximum / validation-loss patience 2; not triggered"],
            ["Optimizer / weight decay", "AdamW / 0.0001"],
            ["Learning rate", "Custom CNN 0.001; ResNet-18 and MobileNetV3 0.0001"],
            ["Scheduler", "ReduceLROnPlateau; factor 0.5, patience 1, validation loss"],
            ["Loss / imbalance", "Class-weighted cross-entropy; weights from training subset"],
            ["Software", "Python 3.14.4; PyTorch 2.14.1+cpu; torchvision 0.29.1+cpu"],
            ["Hardware", "AMD Ryzen 7 5700U; 16 logical CPUs; no GPU; 7.1 GiB RAM"],
        ], 8.5)
        model_rows = [[r["model"], *(f"{float(r[k]):.3f}" for k in
                       ("test_accuracy", "macro_precision", "macro_recall", "macro_f1"))] for r in comparison]
        draw_results_page(pdf, comparison, [
            f"ResNet-18 was best in this run: accuracy {summary['models']['resnet18']['test_accuracy']:.3f}, macro precision {summary['models']['resnet18']['macro_precision']:.3f}, macro recall {summary['models']['resnet18']['macro_recall']:.3f}, and macro F1 {summary['models']['resnet18']['macro_f1']:.3f}.",
            f"The custom CNN achieved {summary['models']['custom_cnn']['test_accuracy']:.3f} accuracy and {summary['models']['custom_cnn']['macro_f1']:.3f} macro F1. MobileNetV3 Small achieved {summary['models']['mobilenet_v3_small']['test_accuracy']:.3f} accuracy and {summary['models']['mobilenet_v3_small']['macro_f1']:.3f} macro F1 after five epochs; its validation loss was still decreasing at the final epoch.",
            "Different learning rates were used for the randomly initialized CNN and pretrained models. All models received the same train subset, validation/test files, image size, batch size, maximum epochs, and early-stopping rule. The short run and low resolution limit the strength of model-family conclusions.",
        ])
        draw_curves_page(pdf)
        draw_analysis_page(pdf, high, low, confusion_pairs)
        draw_image_page(pdf, "12. Examples of correct and incorrect predictions",
                        RESULTS / "correct_and_incorrect_examples.png",
                        "Figure. Six correct and six incorrect ResNet-18 predictions from the held-out test set, with true and predicted classes. The full prediction file is resnet18/test_predictions.csv.")
        draw_text_page(pdf, "13. Limitations, conclusion, and references", [
            "Limitations: training used 10% of the available training split because the machine had no GPU; inputs were reduced to 64×64; MobileNetV3 was still improving at epoch five; controlled backgrounds may inflate performance relative to field images; class labels were not independently reviewed by a plant pathologist; the local dataset mirror and exact licence remain unconfirmed; and perceptual near-duplicate detection is heuristic.",
            "Conclusion: ResNet-18 is the recommended model for this run because it achieved the strongest test accuracy and macro F1. The result is a controlled benchmark, not a production diagnosis. Follow-up work should confirm dataset provenance/licensing, train on all training images at higher resolution on a GPU, seek domain-expert label review, and evaluate on independent field photographs.",
            "References: Hughes & Salathé (2015), arXiv:1511.08060. Mohanty, Hughes & Salathé (2016), Frontiers in Plant Science 7, 1419, doi:10.3389/fpls.2016.01419. Dataset: github.com/spMohanty/PlantVillage-Dataset; Kaggle mirror and current terms: kaggle.com/datasets/abdallahalidev/plantvillage-dataset. Model documentation: docs.pytorch.org/vision/stable/models.html.",
            "Before submission, insert all group-member names and verify the exact source and licence of the local dataset copy.",
        ])

    slides_path = ROOT / "docs" / "presentation_slides.pdf"
    with PdfPages(slides_path) as pdf:
        fig = plt.figure(figsize=(13.333, 7.5)); fig.patch.set_facecolor("#edf4f8")
        fig.text(.08, .76, "Plant Leaf Disease\nClassification", fontsize=34, weight="bold", color="#17324d")
        fig.text(.08, .48, "ITRI626 practical project • 38 classes • PlantVillage", fontsize=19)
        fig.text(.08, .27, "Group members: [Insert names]", fontsize=15)
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13.333, 7.5)); ax.axis("off")
        ax.text(.02,.94,"Problem and dataset",fontsize=27,weight="bold",color="#17324d",transform=ax.transAxes)
        ax.text(.02,.75,"• Input: one RGB leaf image\n• Output: one of 38 crop-condition categories\n• 14 crop species; healthy and disease classes\n• 54,305 source color images; 54,284 after exact-duplicate cleaning\n• Counts range from 152 to 5,507 images per class",fontsize=18,va="top",linespacing=1.65,transform=ax.transAxes)
        ax.imshow(plt.imread(RESULTS / "representative_examples.png"),extent=(.47,.98,.06,.62),aspect="auto")
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13.333, 7.5)); ax.axis("off")
        ax.text(.02,.94,"Data preparation and leakage control",fontsize=27,weight="bold",color="#17324d",transform=ax.transAxes)
        ax.text(.03,.78,"• One representation only: color images\n• Removed 21 byte-identical duplicate files; no unreadable files found\n• Connected UUID matches, SHA-256 duplicates, and dHash-near matches\n• Seed 42; group-aware 70/15/15 split\n• Train 37,998 | validation 8,136 | test 8,150\n• Same split and held-out test for all models",fontsize=16.5,va="top",linespacing=1.65,transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13.333,7.5)); ax.axis("off")
        ax.text(.02,.94,"Three model families",fontsize=27,weight="bold",color="#17324d",transform=ax.transAxes)
        ax.text(.03,.76,"1. Custom CNN — trained from scratch\n2. ResNet-18 — ImageNet pretrained; fine-tuned\n3. MobileNetV3 Small — ImageNet pretrained; fine-tuned\n\nTraining-only augmentation: horizontal/vertical flips and ±15° rotation.\nWeighted cross-entropy handles class imbalance.",fontsize=18,va="top",linespacing=1.7,transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(13.333,7.5))
        names=[r["model"].replace("_"," ") for r in comparison]
        x=np.arange(len(names)); w=.34
        ax.bar(x-w/2,[float(r["test_accuracy"]) for r in comparison],w,label="Accuracy",color="#3d7ea6")
        ax.bar(x+w/2,[float(r["macro_f1"]) for r in comparison],w,label="Macro F1",color="#ef9b45")
        ax.set_xticks(x,names); ax.set_ylim(0,1); ax.set_ylabel("Score"); ax.set_title("Held-out test results",fontsize=27,loc="left",color="#17324d")
        ax.legend(); ax.grid(axis="y",alpha=.2); fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(13.333,7.5)); fig.text(.04,.95,"Learning curves",fontsize=27,weight="bold",color="#17324d")
        for idx,model in enumerate(("custom_cnn","resnet18","mobilenet_v3_small")):
            ax=fig.add_axes([.08,.64-idx*.30,.84,.23]); ax.imshow(plt.imread(RESULTS/model/"learning_curves.png")); ax.axis("off")
            fig.text(.08,.85-idx*.30,model.replace("_"," "),fontsize=12,weight="bold")
        pdf.savefig(fig); plt.close(fig)
        fig, ax=plt.subplots(figsize=(13.333,7.5)); ax.axis("off")
        ax.text(.02,.94,"Where ResNet-18 made errors",fontsize=27,weight="bold",color="#17324d",transform=ax.transAxes)
        ax.imshow(plt.imread(RESULTS/"resnet18"/"confusion_matrix.png"),extent=(.43,.98,.06,.82),aspect="auto")
        lines=[f"{a} → {b}: {n}" for (a,b),n in confusion_pairs.most_common(5)]
        ax.text(.03,.77,"Largest confusions\n"+"\n".join(lines),fontsize=12,va="top",transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(13.333,7.5)); fig.text(.04,.94,"Example predictions",fontsize=27,weight="bold",color="#17324d")
        ax=fig.add_axes([.05,.08,.9,.78]); ax.imshow(plt.imread(RESULTS/"correct_and_incorrect_examples.png")); ax.axis("off")
        pdf.savefig(fig); plt.close(fig)
        fig, ax=plt.subplots(figsize=(13.333,7.5)); ax.axis("off")
        ax.text(.03,.93,"Conclusion and next steps",fontsize=27,weight="bold",color="#17324d",transform=ax.transAxes)
        ax.text(.04,.76,"• ResNet-18 led this run: 85.1% test accuracy; 0.811 macro F1\n• Only 10% of training split; five epochs; 64×64 input\n• CPU-only run; performance is preliminary\n• PlantVillage has controlled backgrounds; field generalization is unknown\n• Verify the local archive’s precise source and licence\n• Repeat on GPU with all training data and evaluate on field images",fontsize=17,va="top",linespacing=1.7,transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)
    print(f"Wrote {report_path} and {slides_path}")


if __name__ == "__main__":
    main()
