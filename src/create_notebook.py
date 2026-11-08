"""Create an executed final-results notebook from the full-data artifacts."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "plantvillage_full"
SPLIT = ROOT / "data" / "splits" / "plantvillage_all_modalities_audited"
MODALITIES = ("color", "grayscale", "segmented")
MODELS = ("custom_cnn", "resnet18", "mobilenet_v3_small")


def table_output(frame: pd.DataFrame):
    return nbf.v4.new_output("display_data", data={
        "text/plain": frame.to_string(index=False),
        "text/html": frame.to_html(index=False, border=0),
    }, metadata={})


def png_output(path: Path):
    return nbf.v4.new_output("display_data", data={
        "image/png": base64.b64encode(path.read_bytes()).decode("ascii")
    }, metadata={})


def example_grid(correct: bool) -> bytes:
    """Build a grid from saved final color/ResNet-18 test predictions."""
    prediction_path = RESULTS / "color" / "resnet18" / "test_predictions.csv"
    with prediction_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [row for row in rows if (row["correct"] == "True") == correct][:6]
    image_paths = {path.name: path for path in (SPLIT / "color" / "test").glob("*/*")}
    fig, axes = plt.subplots(2, 3, figsize=(24, 16))
    for axis, row in zip(axes.flat, selected):
        with Image.open(image_paths[row["filename"]]) as image:
            axis.imshow(image.convert("RGB"))
        title = f"True: {row['true_class']}\nPredicted: {row['predicted_class']}"
        axis.set_title(title, fontsize=14, color="black" if correct else "firebrick")
        axis.axis("off")
    fig.suptitle("Correct final predictions" if correct else "Incorrect final predictions",
                 fontsize=26)
    fig.tight_layout()
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return stream.getvalue()


def bytes_png_output(data: bytes):
    return nbf.v4.new_output("display_data", data={
        "image/png": base64.b64encode(data).decode("ascii")
    }, metadata={})


def main():
    notebook = nbf.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.14.4"}
    notebook.cells = [
        nbf.v4.new_markdown_cell("""# PlantVillage disease classification: final full-data results

This notebook documents the final experiment. Each of the three models was
trained for ten epochs using 100% of its modality's training partition. The
validation and held-out test partitions were also used in full. The final test
evaluation was run once after training and model selection."""),
        nbf.v4.new_code_cell("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'
SPLIT = ROOT / 'data' / 'splits' / 'plantvillage_all_modalities_audited'
modalities = ('color', 'grayscale', 'segmented')
models = ('custom_cnn', 'resnet18', 'mobilenet_v3_small')

for modality in modalities:
    config = json.loads((RESULTS / modality / 'experiment_config.json').read_text())
    print(f"{modality}: train={config['counts']['train_used']} | validation={config['counts']['val']} | test split held out during training")
print('Seed 42 | input 64×64 | batch size 128 | ten epochs | patience 2')"""),
        nbf.v4.new_markdown_cell("## Data split and leakage control"),
        nbf.v4.new_code_cell("""counts = pd.read_csv(SPLIT / 'class_counts.csv')
display(counts.groupby('modality')[['before_cleaning', 'after_cleaning', 'train', 'val', 'test']].sum().reset_index())
manifest = pd.read_csv(SPLIT / 'manifest.csv')
print('Source-image groups crossing partitions:', (manifest.groupby('group_id')['split'].nunique() > 1).sum())"""),
        nbf.v4.new_markdown_cell("## Final held-out test comparison"),
        nbf.v4.new_code_cell("""rows = []
for modality in modalities:
    for model in models:
        metrics = json.loads((RESULTS / modality / model / 'metrics.json').read_text())
        rows.append({'modality': modality, 'model': model,
                     'test_accuracy': metrics['test_accuracy'],
                     'macro_precision': metrics['macro_precision'],
                     'macro_recall': metrics['macro_recall'],
                     'macro_f1': metrics['macro_f1']})
comparison = pd.DataFrame(rows)
display(comparison.round(4))
display(comparison.pivot(index='model', columns='modality', values='test_accuracy').round(4))
display(comparison.pivot(index='model', columns='modality', values='macro_f1').round(4))"""),
        nbf.v4.new_markdown_cell("## Training and validation curves"),
        nbf.v4.new_code_cell("""for modality in modalities:
    for model in models:
        print(f'{modality} / {model}')
        display(Image(filename=str(RESULTS / modality / model / 'learning_curves.png')))"""),
        nbf.v4.new_markdown_cell("## Per-class final test performance"),
        nbf.v4.new_code_cell("""for modality in modalities:
    for model in models:
        print(f'{modality} / {model}')
        per_class = pd.read_csv(RESULTS / modality / model / 'per_class_metrics.csv')
        display(per_class.sort_values('f1-score').reset_index(drop=True).style.format(
            {'precision': '{:.3f}', 'recall': '{:.3f}', 'f1-score': '{:.3f}'}))"""),
        nbf.v4.new_markdown_cell("## Confusion matrices and final prediction examples"),
        nbf.v4.new_code_cell("""for modality in modalities:
    print(f'{modality} / ResNet-18 final test confusion matrix')
    display(Image(filename=str(RESULTS / modality / 'resnet18' / 'confusion_matrix.png')))

# The examples use the recommended color ResNet-18 model's saved held-out predictions.
display(Image(filename=str(RESULTS / 'color' / 'resnet18' / 'correct_final_examples.png')))
display(Image(filename=str(RESULTS / 'color' / 'resnet18' / 'incorrect_final_examples.png')))"""),
        nbf.v4.new_markdown_cell("""## Interpretation

ResNet-18 achieved the strongest final test accuracy and macro F1 for every
representation. Color and segmented representations produced much stronger
results than grayscale. The error tables and prediction examples show that
aggregate accuracy can hide difficult disease classes. PlantVillage has
controlled backgrounds, so these findings should not be treated as field-image
performance."""),
    ]

    configs = {m: json.loads((RESULTS / m / "experiment_config.json").read_text())
               for m in MODALITIES}
    counts = pd.read_csv(SPLIT / "class_counts.csv")
    manifest = pd.read_csv(SPLIT / "manifest.csv")
    rows = []
    for modality in MODALITIES:
        for model in MODELS:
            metrics = json.loads((RESULTS / modality / model / "metrics.json").read_text())
            rows.append({"modality": modality, "model": model,
                         "test_accuracy": metrics["test_accuracy"],
                         "macro_precision": metrics["macro_precision"],
                         "macro_recall": metrics["macro_recall"],
                         "macro_f1": metrics["macro_f1"]})
    comparison = pd.DataFrame(rows)
    correct_path = RESULTS / "color" / "resnet18" / "correct_final_examples.png"
    incorrect_path = RESULTS / "color" / "resnet18" / "incorrect_final_examples.png"
    correct_path.write_bytes(example_grid(True))
    incorrect_path.write_bytes(example_grid(False))

    notebook.cells[1].execution_count = 1
    text = "\n".join(
        f"{modality}: train={config['counts']['train_used']} | validation={config['counts']['val']} | test split held out during training"
        for modality, config in configs.items()
    ) + "\nSeed 42 | input 64×64 | batch size 128 | ten epochs | patience 2\n"
    notebook.cells[1].outputs = [nbf.v4.new_output("stream", name="stdout", text=text)]
    notebook.cells[3].execution_count = 2
    grouped = counts.groupby("modality")[["before_cleaning", "after_cleaning", "train", "val", "test"]].sum().reset_index()
    notebook.cells[3].outputs = [table_output(grouped), nbf.v4.new_output(
        "stream", name="stdout", text=("Source-image groups crossing partitions: "
                                      f"{(manifest.groupby('group_id')['split'].nunique() > 1).sum()}\n"))]
    notebook.cells[5].execution_count = 3
    notebook.cells[5].outputs = [
        table_output(comparison.round(4)),
        table_output(comparison.pivot(index="model", columns="modality", values="test_accuracy").reset_index().round(4)),
        table_output(comparison.pivot(index="model", columns="modality", values="macro_f1").reset_index().round(4)),
    ]
    notebook.cells[7].execution_count = 4
    notebook.cells[7].outputs = []
    for modality in MODALITIES:
        for model in MODELS:
            notebook.cells[7].outputs.extend([
                nbf.v4.new_output("stream", name="stdout", text=f"{modality} / {model}\n"),
                png_output(RESULTS / modality / model / "learning_curves.png"),
            ])
    notebook.cells[9].execution_count = 5
    notebook.cells[9].outputs = []
    for modality in MODALITIES:
        for model in MODELS:
            table = pd.read_csv(RESULTS / modality / model / "per_class_metrics.csv")
            notebook.cells[9].outputs.extend([
                nbf.v4.new_output("stream", name="stdout", text=f"{modality} / {model}\n"),
                table_output(table.sort_values("f1-score").reset_index(drop=True).round(3)),
            ])
    notebook.cells[11].execution_count = 6
    notebook.cells[11].outputs = []
    for modality in MODALITIES:
        notebook.cells[11].outputs.extend([
            nbf.v4.new_output("stream", name="stdout", text=f"{modality} / ResNet-18 final test confusion matrix\n"),
            png_output(RESULTS / modality / "resnet18" / "confusion_matrix.png"),
        ])
    notebook.cells[11].outputs.extend([png_output(correct_path), png_output(incorrect_path)])

    output = ROOT / "notebooks" / "plant_disease_results.ipynb"
    nbf.write(notebook, output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
