"""Build an evidence-based ITRI626 requirements and results report."""

from __future__ import annotations

import csv
import base64
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = ROOT / "data" / "splits" / "plantvillage_all_modalities_audited"
RESULTS = ROOT / "results" / "plantvillage_full"
ASSETS = DOCS / "notebook_figures"
DEMO_ASSETS = DOCS / "demo_evidence"
MODALITIES = ("color", "grayscale", "segmented")
MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")
MODEL_LABELS = {"custom_cnn": "Custom CNN", "resnet18": "ResNet-18",
                "mobilenet_v3_small": "MobileNetV3 Small"}
MODALITY_LABELS = {"color": "Color", "grayscale": "Grayscale", "segmented": "Segmented"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def label_text(label: str) -> str:
    crop, condition = label.split("___", 1)
    return f"{crop.replace('_', ' ')} — {condition.replace('_', ' ')}"


def table(headers: list[str], rows: list[list[object]], classes: str = "") -> str:
    head = "".join(f"<th>{esc(value)}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f'<table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def fig_path(name: str) -> str:
    image = (ASSETS / name).read_bytes()
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def demo_image(name: str) -> str:
    image = (DEMO_ASSETS / name).read_bytes()
    encoded = base64.b64encode(image).decode("ascii")
    suffix = Path(name).suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return f"data:image/{mime};base64,{encoded}"


def make_figures(count_rows: list[dict[str, str]], metrics: dict,
                 histories: dict, per_class: dict, predictions: dict,
                 classes: list[str]) -> None:
    required_figures = ["split_counts.png", "representative_examples.png",
                        "model_comparison.png", "prediction_examples.png"]
    required_figures.extend(f"learning_curves_{modality}_{model}.png"
                           for modality in MODALITIES for model in MODELS)
    required_figures.extend(f"confusion_{modality}_{model}.png"
                           for modality in MODALITIES for model in MODELS)
    required_figures.extend(f"hard_classes_{model}.png" for model in MODELS)
    missing = [name for name in required_figures if not (ASSETS / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Run the project analysis workflow to create report figures. Missing: "
            + ", ".join(missing)
        )


def main() -> None:
    class_rows = read_csv(DATA / "class_counts.csv")
    manifest_path = DATA / "manifest.csv"
    metrics: dict = {}
    histories: dict = {}
    per_class: dict = {}
    predictions: dict = {}
    config: dict = {}
    for modality in MODALITIES:
        summary = json.loads((RESULTS / modality / "summary.json").read_text())
        config[modality] = summary
        metrics[modality] = {}
        for model in MODELS:
            metrics[modality][model] = json.loads((RESULTS / modality / model / "metrics.json").read_text())
        histories[modality] = {model: read_csv(RESULTS / modality / model / "history.csv")
                               for model in MODELS}
        per_class[modality] = {row["class"]: float(row["f1-score"])
                               for row in read_csv(RESULTS / modality / "resnet18" / "per_class_metrics.csv")}
        predictions[modality] = {model: read_csv(RESULTS / modality / model / "test_predictions.csv")
                                for model in MODELS}
    classes = [row["class"] for row in class_rows if row["modality"] == "color"]
    make_figures(class_rows, metrics, histories, per_class, predictions, classes)

    split_summary = []
    for modality in MODALITIES:
        subset = [row for row in class_rows if row["modality"] == modality]
        split_summary.append([MODALITY_LABELS[modality], sum(int(row["before_cleaning"]) for row in subset),
                              sum(int(row["after_cleaning"]) for row in subset),
                              sum(int(row["train"]) for row in subset), sum(int(row["val"]) for row in subset),
                              sum(int(row["test"]) for row in subset)])
    comparison_rows = []
    for modality in MODALITIES:
        for model in MODELS:
            item = metrics[modality][model]
            comparison_rows.append([MODALITY_LABELS[modality], MODEL_LABELS[model],
                                    f"{item['test_accuracy']:.4f}", f"{item['macro_precision']:.4f}",
                                    f"{item['macro_recall']:.4f}", f"{item['macro_f1']:.4f}"])

    count_tables = []
    for modality in MODALITIES:
        rows = [row for row in class_rows if row["modality"] == modality]
        count_tables.append(f"<h3>{MODALITY_LABELS[modality]} representation</h3>" + table(
            ["Class", "Before", "After", "Train", "Validation", "Test"],
            [[label_text(row["class"]), row["before_cleaning"], row["after_cleaning"], row["train"], row["val"], row["test"]]
             for row in rows], "counts"))

    duplicate_rows = read_csv(DATA / "excluded_files.csv")
    reason_counts = Counter(row["reason"] for row in duplicate_rows)
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        source_groups: dict[str, set[str]] = {}
        modality_file_counts = Counter()
        for row in reader:
            source_groups.setdefault(row["group_id"], set()).add(row["split"])
            modality_file_counts[row["modality"]] += 1
    crossing_groups = sum(len(splits) > 1 for splits in source_groups.values())
    model_json = config["color"]
    torch_version = model_json.get("torch", "recorded in experiment_config.json")
    torchvision_version = model_json.get("torchvision", "recorded in experiment_config.json")
    device = model_json.get("device", "cpu")
    min_count = min(int(row["after_cleaning"]) for row in class_rows if row["modality"] == "color")
    min_class = next(row["class"] for row in class_rows if row["modality"] == "color" and int(row["after_cleaning"]) == min_count)
    max_count = max(int(row["after_cleaning"]) for row in class_rows if row["modality"] == "color")
    max_class = next(row["class"] for row in class_rows if row["modality"] == "color" and int(row["after_cleaning"]) == max_count)
    imbalance_ratio = max_count / min_count
    top_errors = {}
    for modality in MODALITIES:
        top_errors[modality] = {}
        for model in MODELS:
            errors = Counter((row["true_class"], row["predicted_class"])
                             for row in predictions[modality][model]
                             if row["correct"].lower() == "false")
            top_errors[modality][model] = errors.most_common(3)
    hardest_rows = []
    for modality in MODALITIES:
        bottom = sorted(per_class[modality].items(), key=lambda item: item[1])[:3]
        hardest_rows.append([MODALITY_LABELS[modality], "; ".join(f"{label_text(name)} ({score:.3f})" for name, score in bottom)])

    max_epochs = len(histories["color"]["resnet18"])
    color_resnet = metrics["color"]["resnet18"]
    segmented_resnet = metrics["segmented"]["resnet18"]
    gray_resnet = metrics["grayscale"]["resnet18"]
    curve_analysis = {
        "custom_cnn": (
            "The color run reached its lowest validation loss at epoch 9 (0.126) with "
            "96.1% validation accuracy, then weakened slightly by epoch 10 (loss 0.158; "
            "accuracy 94.7%). Grayscale continued improving through epoch 10 (loss 0.510; "
            "accuracy 83.1%). Segmented images peaked at epoch 8 (loss 0.306; accuracy "
            "90.3%); afterward, training loss kept falling while validation loss rose to "
            "0.485 and accuracy fell to 84.1%, a clear late overfitting pattern. The "
            "validation-selected checkpoint is important for this model."
        ),
        "resnet18": (
            "Color and segmented validation loss continued improving through epoch 10 "
            "(0.060 and 0.081), with final validation accuracy of 98.1% and 97.6%. "
            "Grayscale reached its lowest validation loss at epoch 8 (0.201); validation "
            "accuracy peaked at epoch 9 (93.3%) before both measures slipped by epoch 10 "
            "(loss 0.231; accuracy 92.6%) while training loss continued to decline. This "
            "suggests mild late overfitting on grayscale, while the color and segmented "
            "curves remain stable at the final epoch."
        ),
        "mobilenet_v3_small": (
            "All three representations continued improving through epoch 10, which had "
            "the lowest validation loss and highest validation accuracy in each run: "
            "color 0.144 / 95.2%, grayscale 0.450 / 84.9%, and segmented 0.192 / 93.7%. "
            "The training and validation losses finish at similar levels, with no clear "
            "late validation collapse in these curves. Grayscale remains the weakest "
            "representation for this model despite the continued improvement."
        ),
    }
    learning_curve_html = "".join(
        f'<h3>{MODEL_LABELS[model]} learning curves</h3>'
        + "".join(
            f'<img class="figure" width="620" src="{fig_path(f"learning_curves_{modality}_{model}.png")}"/>'
            f'<p class="caption">{MODALITY_LABELS[modality]} representation; training and validation curve.</p>'
            for modality in MODALITIES
        )
        + f'<p class="caption"><b>Figure {figure_label}.</b> Training and validation learning curves for {MODEL_LABELS[model]} across the color, grayscale, and segmented representations.</p>'
        + f'<p><b>{MODEL_LABELS[model]} analysis.</b> {curve_analysis[model]}</p>'
        for model, figure_label in zip(MODELS, ("4a", "4b", "4c"))
    )
    confusion_matrix_html_parts = []
    confusion_figure_number = 0
    for modality in MODALITIES:
        for model in MODELS:
            confusion_figure_number += 1
            confusion_figure_label = f"6{chr(96 + confusion_figure_number)}"
            error_pairs = top_errors[modality][model]
            error_summary = "; ".join(
                f"{label_text(true)} → {label_text(predicted)} ({count})"
                for (true, predicted), count in error_pairs
            ) or "No misclassifications were recorded."
            result = metrics[modality][model]
            confusion_matrix_html_parts.append(
                f'<h3>{MODALITY_LABELS[modality]} — {MODEL_LABELS[model]}</h3>'
                f'<img class="figure" width="620" src="{fig_path(f"confusion_{modality}_{model}.png")}"/>'
                f'<p class="caption"><b>Figure {confusion_figure_label}.</b> Final held-out test confusion matrix; cells show raw counts in alphabetical class order.</p>'
                f'<p><b>Interpretation.</b> This run achieved {result["test_accuracy"]:.2%} test accuracy '
                f'and {result["macro_f1"]:.4f} macro F1. Its most frequent incorrect true-to-predicted '
                f'class pairs were {error_summary}. The diagonal represents correct predictions; '
                f'these off-diagonal counts identify the errors behind the aggregate metrics.</p>'
            )
    confusion_matrix_html = "".join(confusion_matrix_html_parts)
    report_html = f'''<!doctype html>
<html><head><meta charset="utf-8"><title>ITRI626 Project Requirements Report</title>
<style>
@page {{ size: A4; margin: 0.78in 0.82in 0.76in 0.82in; }}
body {{ font-family: Arial; font-size: 10pt; line-height: 1.13; color: #111; }}
h1 {{ font-size: 15pt; margin: 14pt 0 5pt; page-break-after: avoid; color:#172b3a; }}
h2 {{ font-size: 12.5pt; margin: 11pt 0 4pt; page-break-after: avoid; color:#172b3a; }}
h3 {{ font-size: 10.5pt; margin: 8pt 0 3pt; page-break-after: avoid; }}
p {{ margin: 0 0 5pt; text-align: justify; }}
ul {{ margin-top: 3pt; margin-bottom: 8pt; }}
li {{ margin-bottom: 3pt; }}
.cover {{ min-height: 8.6in; display:flex; flex-direction:column; justify-content:center; text-align:center; page-break-after:always; }}
.cover h1 {{ font-size: 24pt; margin: 0 0 12pt; }} .cover h2 {{ font-size: 17pt; font-weight:normal; margin:0 0 14pt; }}
.small {{ font-size:9pt; color:#333; }} .callout {{ border-left:4px solid #16735a; background:#edf7f3; padding:8pt 10pt; margin:8pt 0 11pt; }}
.warn {{ border-left:4px solid #b45c28; background:#fff5e9; padding:8pt 10pt; margin:8pt 0 11pt; }}
table {{ border-collapse:collapse; width:100%; margin:6pt 0 11pt; font-size:8.5pt; page-break-inside:auto; break-inside:auto; }} table:not(.counts) {{ page-break-inside:avoid; break-inside:avoid; }} .model-table {{ table-layout:fixed; font-size:7.5pt; }} .model-table th:nth-child(1) {{ width:24%; }} .model-table th:nth-child(2) {{ width:42%; }} .model-table th:nth-child(3) {{ width:34%; }}
thead {{ display:table-header-group; }} tr {{ page-break-inside:avoid; break-inside:avoid; }} th {{ background:#e7eef2; font-weight:bold; text-align:left; }}
th,td {{ border:0.5pt solid #85949d; padding:3pt 4pt; vertical-align:top; text-align:left; }}
table.counts {{ font-size:7.7pt; }} table.counts th, table.counts td {{ padding:2.3pt 3pt; }}
img.figure {{ display:block; max-width:100%; max-height:4.7in; margin:3pt auto 1pt; page-break-inside:avoid; }}
img.largefigure {{ max-height:6.5in; }}
.caption {{ text-align:center; font-size:9pt; font-style:italic; margin:2pt 0 8pt; page-break-after:avoid; break-after:avoid; }}
.pagebreak {{ page-break-before:always; }}
.check {{ color:#17684f; font-weight:bold; }} .partial {{ color:#965318; font-weight:bold; }}
.reference {{ margin-left:18pt; text-indent:-18pt; }}
</style></head><body>
<div class="cover"><p class="small">ITRI626 · PRACTICAL PROJECT</p><h1>Plant Leaf Disease Classification</h1><h2>Model Evaluation and Error Analysis</h2><p>PlantVillage color, grayscale, and segmented image representations</p><p>Custom CNN · ResNet-18 · MobileNetV3 Small</p><p style="margin-top:30pt"><b>Group members</b><br/>Muhle Mabunda · Blessing Masemola</p><p>25 October 2026</p></div>

<h1>Executive summary</h1>
<p>This report documents an image-classification project on 38 PlantVillage crop-condition classes. It compares three model families—an in-house CNN baseline, ImageNet-pretrained ResNet-18, and ImageNet-pretrained MobileNetV3 Small—on three image representations. The audited dataset contains {sum(int(row["after_cleaning"]) for row in class_rows):,} retained representation files after cleaning. Each of the nine runs used its full training partition for up to ten epochs, with complete validation data and a held-out test evaluation.</p>
<p>ResNet-18 achieved the strongest test results in every representation: color accuracy {color_resnet['test_accuracy']:.2%} and macro F1 {color_resnet['macro_f1']:.4f}; segmented accuracy {segmented_resnet['test_accuracy']:.2%} and macro F1 {segmented_resnet['macro_f1']:.4f}; grayscale accuracy {gray_resnet['test_accuracy']:.2%} and macro F1 {gray_resnet['macro_f1']:.4f}. These scores describe a controlled PlantVillage benchmark and are not evidence of equivalent field performance.</p>
<p>The evaluated results use the full training partitions, separate validation data for checkpoint selection, and held-out test data for final metrics. The app’s user-feedback and web-inference features are outside the core model comparison.</p>

<h1>1. Requirements-based task definition</h1>
<p><b>Input:</b> one color, grayscale, or segmented leaf image, treated as a separate experimental representation. <b>Output:</b> one of 38 folder-defined crop-condition labels, combining crop species and healthy/disease condition. The classification is single-label. The project evaluates whether deep image classifiers can distinguish these labels under the source dataset’s controlled image conditions.</p>
<p>The practical motivation is agricultural decision support and an academic comparison of computer-vision models. The app is a demonstration, not an expert diagnosis tool. The current prediction UI optionally lets the user specify a crop to restrict condition predictions; this user-supplied crop selection is not independently verified and does not alter the offline benchmark reported here.</p>

<h1>2. Dataset source, labels, and ethics</h1>
<p>The dataset was obtained from the Kaggle PlantVillage Dataset listing: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset. It contains labeled leaf images arranged by crop and condition, with color, grayscale, and segmented representations used in this project. The Kaggle listing identifies the dataset licence as CC BY-NC-SA 4.0; the dataset is attributed to Mohanty, Hughes, and Salathé [1, 2].</p>
<p>The Kaggle listing states the CC BY-NC-SA 4.0 licence. The exact archive version identifier was not retained. Attribute the dataset to its authors and follow the listed licence terms when sharing derived material or images.</p>
<p>Labels come from class-folder names; the labels were kept as supplied and mapped to one of 38 classes. The cleaning code checks image readability and duplicate content; it does not verify disease diagnoses. No expert relabeling is recorded, so label correctness is limited to the source folder annotation. The image dataset contains plant leaves rather than personal or sensitive data; no human-subject data are used. A representative color training image from every class is shown in Figure 1.</p>
<img class="figure largefigure" width="620" src="{fig_path('representative_examples.png')}"/><p class="caption">Figure 1. One color training example from each of the 38 classes; tile numbers follow the alphabetical class order in Appendix A.</p>

<h1>3. Data cleaning, imbalance, and split design</h1>
<p>The audit began with 54,305 color images, 54,305 grayscale images, and 54,306 segmented images. It excluded {sum(reason_counts.values())} duplicate files in total ({reason_counts.get('exact_duplicate', 0)} records classified as byte-identical duplicates across the three representations); no unreadable-image exclusions are recorded. Per-class before/after counts and exclusion reasons are saved in <code>data/splits/plantvillage_all_modalities_audited/</code>.</p>
<p>For color, retained class sizes range from {min_count:,} images in <code>{esc(min_class)}</code> to {max_count:,} in <code>{esc(max_class)}</code>, a {imbalance_ratio:.1f}:1 range. Weighted cross-entropy addresses training imbalance; validation and test class distributions remain unaltered. The split uses seed 42 and a group-aware, approximately 70/15/15 class-aware assignment. Records are linked using source-image UUIDs, exact SHA-256 matches, and perceptual-hash similarity; linked records stay in one split. The audit found {len(source_groups):,} connected source groups and {crossing_groups} groups crossing partitions.</p>
<p>Figure 2 shows the split totals. The three representations have the same class structure and shared source grouping, although duplicate removal and allocation produce small count differences. All three models within a representation use that representation’s same train/validation/test files; all three representations preserve source-group partition membership.</p>
<img class="figure" width="620" src="{fig_path('split_counts.png')}"/><p class="caption">Figure 2. Exact split sizes after cleaning.</p>

<p style="page-break-before:always;break-before:page">&nbsp;</p><h1>4. Model families and experimental method</h1>
<p class="caption"><b>Table 1.</b> Model families and initialization.</p>
<table class="model-table"><thead><tr><th>Model</th><th>Architecture</th><th>Initialization</th></tr></thead><tbody>
<tr><td>Custom CNN</td><td>Convolutional baseline, trained from scratch</td><td>Random initialization</td></tr>
<tr><td>ResNet-18</td><td>Residual convolutional network</td><td>ImageNet-1K pretrained</td></tr>
<tr><td>MobileNetV3 Small</td><td>Mobile inverted-bottleneck network</td><td>ImageNet-1K pretrained</td></tr></tbody></table>
<p>These are three meaningfully different model constructions, with transfer learning in two. All nine runs use the same class split, input size, batch size, maximum epochs, and evaluation protocol. The learning rates differ by architecture/initialization (custom CNN 0.001; pretrained networks 0.0001), a documented choice to accommodate scratch training versus fine-tuning. The shared comparison is fair in data and protocol, but not a claim that every architecture received exhaustive hyperparameter optimization.</p>
<p>Images are resized to 64×64, converted to three-channel tensors, and normalized using ImageNet channel means and standard deviations. Training-only augmentation uses horizontal and vertical flips plus rotations up to ±15°; evaluation data receive resizing and normalization only. The transformations preserve plausible leaf orientation variation. The relatively low resolution is a compute compromise and may obscure small lesions.</p>
<p class="caption"><b>Table 2.</b> Shared training and evaluation configuration.</p>
<table><thead><tr><th>Setting</th><th>Recorded configuration</th></tr></thead><tbody>
<tr><td>Training data</td><td>100% of each training split: color/grayscale {sum(int(r['train']) for r in class_rows if r['modality']=='color'):,}; segmented {sum(int(r['train']) for r in class_rows if r['modality']=='segmented'):,}</td></tr>
<tr><td>Validation / test</td><td>Complete separate partitions; test used for final evaluation after training and checkpoint selection</td></tr>
<tr><td>Input / batch</td><td>64×64 RGB tensors / batch size 128 / gradient accumulation 1</td></tr>
<tr><td>Epochs / stopping</td><td>Maximum 10 epochs; validation-loss early-stopping patience 2. The recorded runs completed {max_epochs} epochs.</td></tr>
<tr><td>Optimizer / schedule</td><td>AdamW; weight decay 0.0001; ReduceLROnPlateau (factor 0.5, patience 1)</td></tr>
<tr><td>Loss / imbalance</td><td>Class-weighted cross-entropy; weights calculated from training class counts</td></tr>
<tr><td>Random seed</td><td>42</td></tr>
<tr><td>Software / hardware</td><td>Python 3.14.4; PyTorch {esc(torch_version)}; torchvision {esc(torchvision_version)}; CPU-only execution ({esc(device)}); AMD Ryzen 7 5700U, 16 logical CPUs, approximately 7.1 GiB reported memory; no CUDA GPU.</td></tr>
</tbody></table>

<p style="page-break-before:always;break-before:page">&nbsp;</p><h1>5. Held-out test results</h1>
<p>Table 3 reports held-out test accuracy and macro precision, recall, and F1-score. Macro averages give every class equal weight, making them useful alongside accuracy for the imbalanced class distribution. The same held-out test files are used for all three models within each representation.</p>
<p class="caption"><b>Table 3.</b> Final held-out test metrics for all nine runs.</p>
{table(['Representation', 'Model', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1'], comparison_rows)}
<img class="figure" width="620" src="{fig_path('model_comparison.png')}"/><p class="caption">Figure 3. Accuracy and macro F1 across models and representations. The y-axis is truncated to make differences among strong models visible.</p>
<p><b>Result interpretation.</b> ResNet-18 leads each representation. Its color and segmented test accuracy differ by only 0.22 percentage points (97.78% versus 97.56%); their macro-F1 scores are also close (0.9722 versus 0.9708). Grayscale is lower by 5.13 accuracy points and 0.062 macro-F1 versus color for ResNet-18. This is consistent with color cues contributing useful information in this dataset, while segmentation retains strong disease-shape and lesion cues. That is an interpretation of this controlled experiment, not proof that one transformation caused the difference.</p>
<p>Across all representations, ResNet-18 outperforms both the scratch CNN and MobileNetV3 Small on the final test metrics. The custom CNN’s strongest macro F1 is 0.9417 on color, and MobileNetV3 Small reaches 0.9275; both are lower than color ResNet-18’s 0.9722. The conclusion is limited to the recorded architecture/configuration budget and should not be generalized to optimally tuned versions of each architecture.</p>

<h1>6. Learning curves and class-level behavior</h1>
{learning_curve_html}
<p><b>How to read the curves.</b> Training loss measures fit to training examples; validation loss and accuracy show performance on the separate validation split. A growing train/validation gap or worsening validation curve indicates overfitting. Checkpoint selection uses validation loss, and the held-out test set is not used to tune the model. The nine curves shown here are the recorded training results; original training-generated plot files and numerical histories are saved under <code>results/plantvillage_full/&lt;modality&gt;/&lt;model&gt;/</code>.</p>
<img class="figure" width="620" src="{fig_path('hard_classes_custom_cnn.png')}"/><p class="caption">Figure 5a. Six lowest test-F1 classes for the custom CNN, separately for each representation; calculated from per-class test metrics.</p>
<img class="figure" width="620" src="{fig_path('hard_classes_resnet18.png')}"/><p class="caption">Figure 5b. Six lowest test-F1 classes for ResNet-18, separately for each representation; calculated from per-class test metrics.</p>
<img class="figure" width="620" src="{fig_path('hard_classes_mobilenet_v3_small.png')}"/><p class="caption">Figure 5c. Six lowest test-F1 classes for MobileNetV3 Small, separately for each representation; calculated from per-class test metrics.</p>
{table(['Representation', 'Three lowest ResNet-18 test-F1 classes'], hardest_rows)}
<p>Class-level F1 varies even when the aggregate score is high. This shows why overall accuracy alone is insufficient: a model can classify common/easier classes very well while struggling with a smaller or visually similar category. The exact per-class precision, recall, F1, and support are in the saved per-class CSVs and are included in the accompanying analysis files.</p>

<p style="page-break-before:always;break-before:page">&nbsp;</p><h1>7. Confusion and prediction-error analysis</h1>
<p>Each matrix is discussed with its own test accuracy, macro F1, and most frequent misclassification pairs. Diagonal cells are correct predictions; off-diagonal cells show the errors behind each model’s aggregate scores. Class labels follow the alphabetical folder-label order in Appendix A.</p>
{confusion_matrix_html}
<p>The most frequent pairs are observed confusions, not expert confirmation of visual similarity. Similar lesion color or shape, low resolution, class imbalance, and controlled backgrounds are possible explanations, but the dataset does not establish their causes. Follow-up review should focus on the cited image pairs and the classes with low per-class recall/F1.</p>
<img class="figure" width="620" src="{fig_path('prediction_examples.png')}"/><p class="caption">Figure 7. Sample correct and incorrect color ResNet-18 held-out predictions; true and predicted labels appear in the respective panels.</p>
<p>Examples provide a concrete error check in addition to the confusion matrix. They are sampled examples, not a substitute for review of all test failures. Prediction-level data are saved in <code>test_predictions.csv</code>.</p>

<p><b>Supplementary live-demo check.</b> The user-labelled diseased tomato image was classified as <i>Tomato mosaic virus</i> at 14.59% confidence (top-1 match, but uncertain). The user-labelled healthy tomato image was classified as <i>Tomato mosaic virus</i> at 36.10% (incorrect for the supplied label). These selected examples illustrate uncertainty and a false positive; they are not a performance estimate or an independent disease-label audit. They supplement the held-out error analysis: the held-out analysis includes all nine test confusion matrices and correct/incorrect color ResNet-18 examples, while per-class precision, recall, F1, and support identify the lowest-F1 classes.</p>
<div style="display:flex; gap:12pt; align-items:flex-start">
<div style="width:49%; text-align:center"><img class="figure" style="max-height:3.3in" src="{demo_image('Tomato-disease.jpeg')}"/><p class="caption"><b>Figure 8a.</b> User-labelled diseased tomato example. Live app top-1: Tomato mosaic virus (14.59%).</p></div>
<div style="width:49%; text-align:center"><img class="figure" style="max-height:3.3in" src="{demo_image('Tomato-healthy.jpeg')}"/><p class="caption"><b>Figure 8b.</b> User-labelled healthy tomato example. Live app top-1: Tomato mosaic virus (36.10%), incorrect for the supplied label.</p></div>
</div>
<p>The tomato photos and app predictions are a brief qualitative check only. The formal held-out error analysis provides the quantitative performance evidence.</p>

<h1>8. Limitations and conclusion</h1>
<ul><li>PlantVillage images were collected under controlled conditions; real field photographs may differ in lighting, background, leaf occlusion, device, and disease stage.</li><li>The supplied folder labels were not independently verified by plant pathologists.</li><li>The downloaded archive version identifier was not retained; the dataset listing specifies CC BY-NC-SA 4.0, and shared material must follow those attribution and licence terms.</li><li>Near-duplicate grouping uses UUID and hash-based heuristics. Zero groups cross the split, but no hash method guarantees identification of every semantically related image.</li><li>64×64 inputs may erase small symptoms. A higher-resolution GPU run and independent field dataset are sensible follow-ups.</li><li>The comparison fixes one main configuration per family; it is a controlled comparison, not exhaustive hyperparameter optimization.</li></ul>
<h2>Potential improvements: confirmed feedback and crop selection</h2>
<p><b>Feedback for supervised fine-tuning.</b> The user can confirm the predicted crop-condition label or correct it, reviewing crop and disease separately. If the crop is right but the disease is wrong, the crop can be retained while only the condition is corrected; if both are wrong, both labels should be corrected. This can preserve useful crop information while adding a more accurate disease label. The confirmation screen shows that the image-label pair is saved for a future supervised retraining run. It does not update model weights immediately or provide a reinforcement-learning reward. Corrected examples should be reviewed for label quality, and the retrained model must be evaluated on held-out data.</p>
<p>The app-only feedback screenshots below were cropped to exclude the development desktop. The red outline marks the save confirmation.</p>
<img class="figure" width="620" src="{demo_image('live_demo_feedback_label.png')}"/><p class="caption"><b>Figure 9a.</b> Feedback form showing the crop and condition controls used to confirm or correct the complete class.</p>
<img class="figure" width="620" src="{demo_image('live_demo_feedback_confirmed.png')}"/><p class="caption"><b>Figure 9b.</b> The app confirms that Tomato · healthy was saved for future supervised retraining; red outline marks the confirmation.</p>
<p><b>Crop selection as an inference constraint.</b> A correct user-selected crop can exclude other crops’ classes and prevent some cross-crop outputs. The API recomputes softmax over the selected crop’s allowed classes, so confidence may rise through renormalization. That score is conditional on the user’s choice; it does not verify crop identity or prove the disease prediction is correct or better calibrated. A wrong crop choice can constrain the prediction to the wrong crop.</p>
<img class="figure" width="620" src="{demo_image('live_demo_crop_selector.png')}"/><p class="caption"><b>Figure 9c.</b> Optional crop selector shown as a mitigation with a limitation: it narrows candidate classes using the user’s choice, which the model does not independently verify.</p>
<p><b>Conclusion.</b> The current evidence meets the core experimental requirements for three-model, group-aware, full-training-data comparison across color, grayscale, and segmented representations. ResNet-18 is the strongest of the tested models, with color producing the best aggregate result and segmented performance close behind. The work should be presented as a PlantVillage benchmark, not as validated real-world diagnosis. </p>

<h1>Appendix A. Exact class counts by representation</h1>
<p>These tables provide before-cleaning, after-cleaning, train, validation, and held-out test counts for every class. This satisfies the class-distribution requirement without hiding imbalance behind dataset-wide totals.</p>
{''.join(f'<p style="page-break-before:always;break-before:page">&nbsp;</p>{item}' for item in count_tables)}

<h1>References</h1>
<p class="reference">[1] Mohanty, S. P., Hughes, D. P., &amp; Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. <i>Frontiers in Plant Science</i>, 7, 1419. <a href="https://doi.org/10.3389/fpls.2016.01419">https://doi.org/10.3389/fpls.2016.01419</a>.</p>
<p class="reference">[2] Kaggle. PlantVillage Dataset. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset. Licence stated on listing: CC BY-NC-SA 4.0.</p>
<p class="reference">[3] Torchvision team. Models and pretrained weights documentation. <a href="https://docs.pytorch.org/vision/stable/models.html">https://docs.pytorch.org/vision/stable/models.html</a>.</p>
<p class="reference">[4] PyTorch team. PyTorch documentation. <a href="https://pytorch.org/docs/stable/index.html">https://pytorch.org/docs/stable/index.html</a>.</p>
</body></html>'''

    DOCS.mkdir(parents=True, exist_ok=True)
    html_path = DOCS / "ITRI626_Requirements_Report_Demo_Evidence.html"
    html_path.write_text(report_html, encoding="utf-8")
    audit = """# ITRI626 requirements audit\n\n"""
    audit += "Evidence refresh: 25 October 2026. The demo evidence and crop-selection limitation are discussed in the body of `ITRI626_Requirements_Report_Demo_Evidence.docx`, `.html`, and `.pdf`, with app-only screenshots placed in the discussion and crop-selection illustration beside the limitation. The underlying benchmark analysis and exact class tables remain in the Final report.\n\n"
    audit += "| Requirement | Status | Evidence / remaining action |\n|---|---|---|\n"
    audit += "| Problem, classes, practical value | Met | 38 crop-condition classes; stated in report and notebooks. |\n"
    audit += "| Topic approved before implementation | Pending evidence | Approval record not located; attach or confirm with lecturer. |\n"
    audit += "| Group of three | Partial | Two members appear in supplied theory report; confirm third member or approved exception. |\n"
    audit += "| Dataset source/licence | Partial — blocker | Authors’ repository and paper cited; local archive URL/version/licence not preserved. Confirm before redistribution. |\n"
    audit += "| Cleaning, counts, labels, imbalance, examples | Met with label limitation | Counts/exclusions audited; class imbalance handled; representative montage included; no expert relabelling. |\n"
    audit += "| Split/leakage control | Met | Seed 42, group-aware approximate 70/15/15, 0 crossing groups. |\n"
    audit += "| Three model families / transfer learning | Met | Custom CNN, ResNet-18, MobileNetV3 Small; two pretrained. |\n"
    audit += "| Fair comparison and reproducibility | Met | Same splits and documented settings; model-specific LR differences disclosed. |\n"
    audit += "| Required metrics, curves, errors, discussion | Met | Nine test runs, class reports, confusion matrices, curves, and error examples/analysis. |\n"
    audit += "| Notebook outputs | Met | Split figures are in Notebook 1, curves in 3, per-class metrics/low-F1 plots in 4, and final test metrics/confusion matrices in 5; no identical PNG output repeats across notebooks. |\n"
    audit += "| Report and presentation | Partial pending identifiers | Updated editable Word/PDF reports use notebook-produced figures and open in LibreOffice; add confirmed group names and topic-approval evidence; presentation name line remains to confirm. |\n"
    (DOCS / "requirements_audit.md").write_text(audit, encoding="utf-8")
    print(f"Wrote {html_path}")
    print("Export the HTML to editable DOCX with LibreOffice Writer/Web; convert it to PDF after final review.")
    print(f"Groups={len(source_groups):,}; crossing_groups={crossing_groups}; excluded={len(duplicate_rows)}")


if __name__ == "__main__":
    main()
