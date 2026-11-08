"""Create representative-class, prediction-error, and class-metric assets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


def draw_grid(items, output: Path, columns: int, cell: tuple[int, int], labels):
    width, height = cell
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width, rows * (height + 54)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, item in enumerate(items):
        image = Image.open(item).convert("RGB")
        image.thumbnail((width - 14, height - 12))
        x = (index % columns) * width + (width - image.width) // 2
        y = (index // columns) * (height + 54) + (height - image.height) // 2
        canvas.paste(image, (x, y))
        text = labels[index]
        draw.multiline_text(((index % columns) * width + 7,
                             (index // columns) * (height + 54) + height + 2),
                            text, fill="black", spacing=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    root = Path("data/legacy_splits/plantvillage_color_audited")
    out = Path("results/plantvillage")
    classes = sorted(path.name for path in (root / "train").iterdir() if path.is_dir())
    representatives, representative_labels = [], []
    for name in classes:
        candidates = sorted(path for path in (root / "train" / name).iterdir() if path.is_file())
        representatives.append(candidates[0])
        representative_labels.append(name.replace("___", "\n").replace("_", " ")[:38])
    draw_grid(representatives, out / "representative_examples.png", 5, (250, 170), representative_labels)

    best = max(("custom_cnn", "resnet18", "mobilenet_v3_small"),
               key=lambda name: json.loads((out / name / "metrics.json").read_text())["macro_f1"])
    prediction_file = out / best / "test_predictions.csv"
    correct, incorrect = [], []
    with prediction_file.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            (correct if row["correct"] == "True" else incorrect).append(row)
    chosen = correct[:6] + incorrect[:6]
    paths = [root / "test" / row["true_class"] / row["filename"] for row in chosen]
    labels = [f"{'Correct' if row['correct']=='True' else 'Error'}\nTrue: {row['true_class'].replace('___',' / ')}\n"
              f"Pred: {row['predicted_class'].replace('___',' / ')}" for row in chosen]
    draw_grid(paths, out / "correct_and_incorrect_examples.png", 3, (330, 230), labels)

    summary = {"model": best, "correct_samples": sum(row["correct"] == "True" for row in chosen),
               "incorrect_samples": sum(row["correct"] != "True" for row in chosen)}
    (out / "error_analysis.json").write_text(json.dumps(summary, indent=2))
    for model in ("custom_cnn", "resnet18", "mobilenet_v3_small"):
        metrics = json.loads((out / model / "metrics.json").read_text())["report"]
        fields = ("class", "precision", "recall", "f1-score", "support")
        for target in (out / model / "per_class_metrics.csv",
                       out / "per_class_metrics.csv" if model == best else None):
            if target is None:
                continue
            with target.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
                for label in classes:
                    row = metrics[label]
                    writer.writerow({"class": label, **{key: row[key] for key in fields[1:]}})

    print(f"Best macro-F1 model: {best}; sample predictions saved; representative examples: {len(classes)}")


if __name__ == "__main__":
    main()
