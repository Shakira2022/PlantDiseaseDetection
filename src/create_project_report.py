"""Generate the project report source and print-ready HTML from saved results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import mistune


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "plantvillage"
SPLIT = ROOT / "data" / "legacy_splits" / "plantvillage_color_audited"


def main():
    summary = json.loads((RESULTS / "summary.json").read_text())
    config = json.loads((RESULTS / "experiment_config.json").read_text())
    with (SPLIT / "class_counts.csv").open(newline="", encoding="utf-8") as stream:
        counts = list(csv.DictReader(stream))
    with (RESULTS / "model_comparison.csv").open(newline="", encoding="utf-8") as stream:
        comparison = list(csv.DictReader(stream))
    with (RESULTS / "resnet18" / "test_predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    resnet_metrics = json.loads((RESULTS / "resnet18" / "metrics.json").read_text())["report"]
    from collections import Counter
    errors = Counter((row["true_class"], row["predicted_class"]) for row in predictions if row["correct"] == "False")
    top_errors = errors.most_common(8)
    total = sum(int(row["before_cleaning"]) for row in counts)
    retained = sum(int(row["after_cleaning"]) for row in counts)
    min_class = min(counts, key=lambda row: int(row["after_cleaning"]))
    max_class = max(counts, key=lambda row: int(row["after_cleaning"]))
    ratio = int(max_class["after_cleaning"]) / int(min_class["after_cleaning"])

    model_table = "| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |\n|---|---:|---:|---:|---:|\n"
    for row in comparison:
        model_table += (f"| {row['model']} | {float(row['test_accuracy']):.3f} | "
                        f"{float(row['macro_precision']):.3f} | {float(row['macro_recall']):.3f} | "
                        f"{float(row['macro_f1']):.3f} |\n")
    class_table = "| Class label | Before cleaning | After cleaning | Train | Validation | Test | ResNet precision | ResNet recall | ResNet F1 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for row in counts:
        metrics = resnet_metrics[row["class"]]
        class_table += (f"| {row['class']} | {row['before_cleaning']} | {row['after_cleaning']} | "
                        f"{row['train']} | {row['val']} | {row['test']} | {metrics['precision']:.3f} | "
                        f"{metrics['recall']:.3f} | {metrics['f1-score']:.3f} |\n")
    error_table = "| True class | Predicted class | Count |\n|---|---|---:|\n"
    for (true, pred), n in top_errors:
        error_table += f"| {true} | {pred} | {n} |\n"
    per_class = [(label, values["f1-score"]) for label, values in resnet_metrics.items()
                 if isinstance(values, dict) and "f1-score" in values
                 and label not in {"macro avg", "weighted avg"}]
    strongest = max(per_class, key=lambda item: item[1])
    weakest = min(per_class, key=lambda item: item[1])

    report = f"""# Plant Leaf Disease Classification with Deep Learning

**ITRI626 Practical Project**  
**Group members:** [Add the names of all three members]  
**Date:** 19 October 2026

## Abstract

This project compares three image-classification families on 38 PlantVillage crop and health-condition classes: a small custom convolutional neural network (CNN), ImageNet-pretrained ResNet-18, and ImageNet-pretrained MobileNetV3 Small. We prepared {total:,} color images, excluded 21 byte-identical duplicates, grouped related images before a seeded 70/15/15 train/validation/test split, and evaluated all models on the same held-out test set. Because the available machine has no GPU, the run used a seeded, per-class 10% subset of training images (3,801 images), 64×64 inputs, and five epochs. ResNet-18 performed best, with {summary['models']['resnet18']['test_accuracy']:.1%} test accuracy and {summary['models']['resnet18']['macro_f1']:.3f} macro F1. These are preliminary results on controlled-background images and a constrained training setup; they should not be interpreted as evidence of field performance.

<div class="page-break"></div>

## 1. Introduction and problem definition

Plant diseases can reduce crop yield and quality. This project studies whether a leaf image can be classified into one of the dataset's 38 plant-condition categories. The input is an RGB leaf photograph; the output is exactly one folder-defined class, combining a crop name and a health or disease label. The intended value is an image-classification baseline for agricultural decision support. It is not a clinical or field diagnostic system, and the dataset's uniform backgrounds limit real-world claims.

The project compares a compact CNN trained from scratch with two different pretrained convolutional model families. All three models use the same data partitions and test set. Model choice is based on validation loss; the held-out test set is used only for final evaluation.

## 2. Dataset source, classes, and use conditions

The local folder contains the PlantVillage `color` subset and its 38 class directories. The dataset is attributed to Mohanty, Hughes, and Salathé (2016), whose work introduced image-based plant-disease classification from the PlantVillage collection. The dataset is publicly mirrored at [the PlantVillage Kaggle listing](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and in [the original project repository](https://github.com/spMohanty/PlantVillage-Dataset).

The local download did not retain its URL, version, or licence file, so we cannot establish which mirror supplied these exact files. The Kaggle listing currently states CC BY-NC-SA 4.0; other mirrors identify different terms. This report records that uncertainty rather than treating one mirror's licence as confirmed. Before redistribution, confirm the original download source, licence, attribution, non-commercial restrictions, and share-alike conditions for the actual copy. The project uses the data for coursework and cites the original dataset paper: D. P. Hughes and M. Salathé, “An open access repository of images on plant health to enable the development of mobile disease diagnostics” (2015), and S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using Deep Learning for Image-Based Plant Disease Detection,” *Frontiers in Plant Science* 7 (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).

The class definitions are the 38 supplied crop/disease folder names. We retained all classes so healthy and diseased categories across the represented crops remain in scope. Labels were read from folder names and checked for a consistent one-folder/one-label structure. No label was changed. The files do not provide expert re-annotations; visual disease labels have not been independently verified by a plant pathologist. No images involving people or sensitive records are used.

<div class="page-break"></div>

## 3. Data cleaning, imbalance, and leakage prevention

The color subset contained {total:,} files before cleaning. The script confirmed that image files could be decoded while producing difference hashes. It removed {total-retained} byte-identical copies; it found no unreadable images. No irrelevant or uncertain-label images were flagged automatically, and folder-derived labels were preserved. The cleaning decisions are listed in `data/legacy_splits/plantvillage_color_audited/excluded_files.csv`.

Counts varied from {min_class['after_cleaning']} images in `{min_class['class']}` to {max_class['after_cleaning']} in `{max_class['class']}` (about {ratio:.1f}:1), so the dataset is imbalanced. Training used class-weighted cross-entropy, with weights calculated from the sampled training data. We did not rebalance validation or test data.

To reduce leakage, only the color representation was used. The split script keeps files with a shared PlantVillage UUID, an identical SHA-256 hash, or a difference-hash Hamming distance of at most four in the same connected group. These groups are assigned as a unit with seed 42 using a class-aware allocation close to 70/15/15. The method captures known UUID identity and exact/visually near-identical images; its perceptual-hash threshold is a heuristic, so it cannot guarantee detection of every semantic related-image pair. The split manifest records every file, class, group, split, UUID, and hash.

After cleaning, {retained:,} images were partitioned: {config['counts']['train_available']:,} train, {config['counts']['val']:,} validation, and {config['counts']['test']:,} test. The class distribution is recorded below and in `class_counts.csv`.

{class_table}

<div class="page-break"></div>

## 4. Representative images and preprocessing

Figure 1 shows one training example from each class. The data are centered leaf photographs on relatively plain backgrounds. We resized RGB images to {config['image_size']}×{config['image_size']} pixels, converted them to tensors, and normalized channels with ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Evaluation used resizing and normalization only.

![One representative training image per class](../results/plantvillage/representative_examples.png)

Training-only augmentation used horizontal flips, vertical flips, and rotations up to ±15°. Leaves can be viewed in varying orientations, so these transformations are plausible. Validation and test images were never augmented. Resizing to 64×64 is a compute-driven compromise and may remove small visual disease cues.

## 5. Models and transfer learning

1. **Custom CNN:** four convolutional blocks with batch normalization, ReLU, max pooling, and adaptive average pooling, followed by a dropout layer and 38-class output. This is the from-scratch baseline.
2. **ResNet-18:** residual CNN initialized with torchvision `ResNet18_Weights.DEFAULT` (ImageNet-1K V1). The final fully connected layer was replaced with a 38-class layer; the network was fine-tuned end to end.
3. **MobileNetV3 Small:** mobile inverted-bottleneck CNN initialized with torchvision `MobileNet_V3_Small_Weights.DEFAULT` (ImageNet-1K V1). The final classifier layer was replaced and the network was fine-tuned end to end.

The pretrained weights were downloaded from the official torchvision model releases. The custom CNN, ResNet, and MobileNet represent three different architecture families, and both pretrained models satisfy the transfer-learning requirement.

<div class="page-break"></div>

## 6. Experimental setup and reproducibility

All models used the same seeded split and the same deterministic class-stratified 10% sample of its training partition: {config['counts']['train_used']:,} of {config['counts']['train_available']:,} available training images. The 8,136 validation images and 8,150 test images were used in full for every model. This reduced training sample was necessary because the available environment has no CUDA GPU; it limits the strength of conclusions and is a reason to repeat the experiment on GPU with the full training split.

| Setting | Value |
|---|---|
| Random seed | 42 |
| Input | RGB, 64×64 |
| Batch size | 128; no gradient accumulation |
| Epochs | 5 maximum per model; validation-loss early stopping patience 2 (not triggered) |
| Optimizer | AdamW; weight decay 0.0001 |
| Learning rates | Custom CNN 0.001; ResNet-18 and MobileNetV3 0.0001 |
| Schedule | ReduceLROnPlateau on validation loss; factor 0.5, patience 1 |
| Loss | Class-weighted cross-entropy |
| Augmentation | Training-only horizontal/vertical flip and ±15° rotation |
| Software | Python 3.14.4; PyTorch 2.14.1+cpu; torchvision 0.29.1+cpu |
| Hardware | AMD Ryzen 7 5700U CPU, 16 logical CPUs; no GPU; 7.1 GiB system memory |

The same setup was used for each model; learning rates differed to suit random initialization versus pretrained fine-tuning. Checkpoints were selected using validation loss. Results and exact software settings are saved under `results/plantvillage/`.

## 7. Results

All metrics below are from the same held-out test split. Macro metrics give each of the 38 classes equal weight, making them informative under imbalance.

{model_table}

ResNet-18 was the strongest model in this run at {summary['models']['resnet18']['test_accuracy']:.1%} accuracy and {summary['models']['resnet18']['macro_f1']:.3f} macro F1. The custom CNN reached {summary['models']['custom_cnn']['test_accuracy']:.1%} accuracy but lower macro F1 ({summary['models']['custom_cnn']['macro_f1']:.3f}). MobileNetV3 Small reached {summary['models']['mobilenet_v3_small']['test_accuracy']:.1%} accuracy and {summary['models']['mobilenet_v3_small']['macro_f1']:.3f} macro F1 after five epochs. It was still improving at the final epoch, so this comparison reflects the specified short CPU run rather than each architecture's maximum achievable performance.

<div class="page-break"></div>

## 8. Learning curves and per-class performance

Figure 2 contains training loss, validation loss, and validation accuracy for each model. Training and validation loss decreased in this run. The best checkpoint for each model was saved according to validation loss; the separate test set was not used to select an epoch.

![Custom CNN learning curves](../results/plantvillage/custom_cnn/learning_curves.png)

![ResNet-18 learning curves](../results/plantvillage/resnet18/learning_curves.png)

![MobileNetV3 Small learning curves](../results/plantvillage/mobilenet_v3_small/learning_curves.png)

The complete per-class precision, recall, and F1 reports for every model are stored in each model's `metrics.json`; the ResNet-18 per-class table is in `per_class_metrics.csv`. ResNet-18's strongest class was `{strongest[0]}` (F1 {strongest[1]:.3f}); its weakest was `{weakest[0]}` (F1 {weakest[1]:.3f}), showing that aggregate accuracy hides difficult categories.

<div class="page-break"></div>

## 9. Confusion matrix and error analysis

Figure 3 shows the ResNet-18 confusion matrix. The largest observed off-diagonal counts included similar-looking disease categories:

{error_table}

Confusions between tomato leaf conditions, grape diseases, and corn leaf spots are plausible because these diseases can share visible color and lesion patterns, especially at 64×64 resolution. Errors between crop species can also occur when the model relies on leaf shape or background rather than disease symptoms. This is an interpretation of the predictions, not a verified diagnosis of the cause.

![ResNet-18 confusion matrix](../results/plantvillage/resnet18/confusion_matrix.png)

Figure 4 shows six correct and six incorrect held-out predictions from ResNet-18 with their true and predicted labels. Per-image predictions are also saved in `resnet18/test_predictions.csv` for follow-up review.

![Correct and incorrect held-out predictions](../results/plantvillage/correct_and_incorrect_examples.png)

## 10. Limitations and conclusion

This experiment has four main limitations. First, only 10% of the training split was used because this machine is CPU-only; MobileNetV3 was still improving at epoch five. Second, 64×64 resizing may obscure small lesions. Third, PlantVillage images were collected under controlled conditions, so performance may drop on field photographs with varied lighting, backgrounds, and camera devices. Fourth, the local archive's original mirror and exact licence were not retained, and class-folder labels were not independently checked by a plant pathologist. The near-duplicate grouping threshold also remains a heuristic.

Within these constraints, ResNet-18 is the recommended model for this run because it achieved the best held-out accuracy and macro F1. It should be treated as a promising benchmark result, not a deployable plant-health diagnostic. A stronger follow-up should confirm the dataset provenance and licence, train on all available training images with a GPU, use higher input resolution, inspect the difficult classes with a domain expert, and evaluate on an independent field-image dataset.

## References

1. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060.
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
3. PlantVillage dataset repository. https://github.com/spMohanty/PlantVillage-Dataset
4. Kaggle. PlantVillage Dataset listing and current licence information. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
5. PyTorch Torchvision model documentation: ResNet-18 and MobileNetV3 Small weight variants. https://docs.pytorch.org/vision/stable/models.html

**Submission check:** Add the three group-member names and confirm the precise dataset source/licence for the local archive before final submission.
"""

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "project_report.md").write_text(report, encoding="utf-8")
    body = mistune.create_markdown(escape=False, plugins=["table"])(report)
    html = """<!doctype html><html><head><meta charset="utf-8"><style>
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font: 10.5pt Arial, sans-serif; line-height: 1.38; color: #1c2430; }
h1 { font-size: 23pt; } h2 { font-size: 15pt; margin-top: 12pt; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; }
th, td { border: 1px solid #adb8c4; padding: 3px 5px; vertical-align: top; }
th { background: #e9eef4; } img { max-width: 100%; max-height: 235mm; object-fit: contain; }
.page-break { break-before: page; page-break-before: always; height: 1px; }
""" + "</style></head><body>" + body + "</body></html>"
    (docs / "project_report.html").write_text(html, encoding="utf-8")
    print(f"Wrote {docs / 'project_report.md'} and {docs / 'project_report.html'}")


if __name__ == "__main__":
    main()
