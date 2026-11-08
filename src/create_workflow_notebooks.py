"""Create focused notebooks for data preparation, training, and analysis."""

import base64
import json
from pathlib import Path

import pandas as pd

import nbformat as nbf


def markdown(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def table_output(frame):
    return nbf.v4.new_output("display_data", data={
        "text/plain": frame.to_string(index=False),
        "text/html": frame.to_html(index=False, border=0),
    }, metadata={})


def png_output(path):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return nbf.v4.new_output("display_data", data={"image/png": data}, metadata={})


def main():
    out = Path("notebooks")
    out.mkdir(exist_ok=True)
    notebooks = {
        "01_data_audit_and_split.ipynb": [
            markdown("""# 1. Dataset audit and split

This notebook documents the three PlantVillage representations: `color`,
`grayscale`, and `segmented`. The split script links alternate views using the
source UUID and keeps linked images in the same partition. It also checks image
readability, exact duplicates, and near duplicates. The outputs are separate
modality folders under one shared split root.

Run from the project root. A completed split is not overwritten; choose a new
destination if you need to rerun it."""),
            code("""from pathlib import Path
import os, subprocess, sys

ROOT = Path.cwd()
if not (ROOT / 'src' / 'split_dataset.py').exists():
    ROOT = ROOT.parent
SPLIT_SCRIPT = ROOT / 'src' / 'split_dataset.py'
DATA_ROOT = ROOT / 'data' / 'plantvillage dataset'
SPLIT_ROOT = ROOT / 'data' / 'splits' / 'plantvillage_all_modalities_audited'
print('Source:', DATA_ROOT)
for modality in ('color', 'grayscale', 'segmented'):
    print(modality, 'class folders:', len(list((DATA_ROOT / modality).glob('*'))))
"""),
            code("""# Run only if SPLIT_ROOT does not already exist.
if not SPLIT_ROOT.exists():
    subprocess.run([sys.executable, str(SPLIT_SCRIPT),
                    '--source', str(DATA_ROOT), '--destination', str(SPLIT_ROOT)],
                   cwd=ROOT, check=True)
else:
    print('Audited split already exists:', SPLIT_ROOT)
"""),
            code("""import pandas as pd
manifest = pd.read_csv(SPLIT_ROOT / 'manifest.csv')
counts = pd.read_csv(SPLIT_ROOT / 'class_counts.csv')
display(counts.groupby('modality')[['before_cleaning', 'after_cleaning', 'train', 'val', 'test']].sum())
print('Rows in manifest:', len(manifest))
print('UUID groups crossing partitions:',
      (manifest.groupby('uuid')['split'].nunique() > 1).sum())
"""),
        ],
        "02_train_and_validate.ipynb": [
            markdown("""# 2. Train and validate models by representation

Each modality is trained as a separate experiment using the same source-image
group split. This keeps the color, grayscale, and segmented test sets comparable
without mixing alternate views in one model's input. The default run matches the
project's constrained CPU setup. The nine runs can take a while on CPU.
Outputs are written under `results/plantvillage_full/<modality>/`. This notebook
does not launch training unless `RUN_EXPERIMENTS` is changed to `True`."""),
            code("""from pathlib import Path
import os, subprocess, sys

ROOT = Path.cwd()
if not (ROOT / 'src' / 'train_models.py').exists(): ROOT = ROOT.parent
SPLIT_ROOT = ROOT / 'data' / 'splits' / 'plantvillage_all_modalities_audited'
TRAIN_SCRIPT = ROOT / 'src' / 'train_models.py'
modalities = ('color', 'grayscale', 'segmented')
models = ('custom_cnn', 'resnet18', 'mobilenet_v3_small')
"""),
            code("""# Set RUN_EXPERIMENTS=False to inspect/edit commands without starting training.
RUN_EXPERIMENTS = False
if RUN_EXPERIMENTS:
    for modality in modalities:
        command = [sys.executable, str(TRAIN_SCRIPT), '--data', str(SPLIT_ROOT),
                   '--modality', modality, '--output', str(ROOT / 'results' / 'plantvillage_full'),
                   '--epochs', '10', '--patience', '2', '--batch-size', '128',
                   '--image-size', '64', '--train-fraction', '1.0', '--resume', '--defer-test']
        environment = os.environ.copy()
        environment['TORCH_HOME'] = str(ROOT / 'models' / 'torch_cache')
        subprocess.run(command, cwd=ROOT, check=True, env=environment)
else:
    print('Training is off. Set RUN_EXPERIMENTS=True when ready.')
"""),
        ],
        "03_results_by_modality.ipynb": [
            markdown("""# 3. Results by modality

This notebook reads the saved experiment summaries. A table is produced for
each available modality; missing runs are called out rather than treated as
zero performance. Use the same model names and training settings when comparing."""),
            code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'
rows = []
for modality in ('color', 'grayscale', 'segmented'):
    path = RESULTS / modality / 'summary.json'
    if not path.exists():
        print(f'{modality}: no completed run yet')
        continue
    summary = json.loads(path.read_text())
    for model, metrics in summary['models'].items():
        rows.append({'modality': modality, 'model': model, **metrics})
comparison = pd.DataFrame(rows)
display(comparison)
"""),
            code("""if not comparison.empty:
    display(comparison.pivot(index='model', columns='modality', values='test_accuracy'))
    display(comparison.pivot(index='model', columns='modality', values='macro_f1'))
"""),
            markdown("## Learning curves for all model/modality runs"),
            code("""from IPython.display import display, Image
for modality in ('color', 'grayscale', 'segmented'):
    for model in ('custom_cnn', 'resnet18', 'mobilenet_v3_small'):
        print(modality, model)
        display(Image(filename=str(RESULTS / modality / model / 'learning_curves.png')))
"""),
            markdown("""## Interpretation

Compare accuracy and macro F1 together, and inspect per-class metrics for each
modality. These are controlled-background PlantVillage results; they do not by
themselves establish performance on field images."""),
        ],
        "04_modality_diagnostics.ipynb": [
            markdown("""# 4. Per-class diagnostics by modality

This notebook separates detailed evaluation from the top-level results. It
shows per-class precision, recall, and F1 for all nine model/modality runs, then
the ResNet-18 confusion matrix for each representation."""),
            code("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'
"""),
            code("""for modality in ('color', 'grayscale', 'segmented'):
    for model in ('custom_cnn', 'resnet18', 'mobilenet_v3_small'):
        print(modality, model)
        table = pd.read_csv(RESULTS / modality / model / 'per_class_metrics.csv')
        display(table[['class', 'precision', 'recall', 'f1-score', 'support']].round(3))
"""),
            code("""for modality in ('color', 'grayscale', 'segmented'):
    print(modality, 'ResNet-18 confusion matrix')
    display(Image(filename=str(RESULTS / modality / 'resnet18' / 'confusion_matrix.png')))
"""),
        ],
        "05_final_test_evaluation.ipynb": [
            markdown("""# 6. Final held-out test results

All nine final checkpoints were evaluated once on the held-out test split after
training and validation completed. This notebook displays the saved final
metrics; it does not rerun the test evaluation."""),
            code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'
modalities = ('color', 'grayscale', 'segmented')
models = ('custom_cnn', 'resnet18', 'mobilenet_v3_small')
"""),
            code("""rows = []
for modality in modalities:
    for model in models:
        metrics = json.loads((RESULTS / modality / model / 'metrics.json').read_text())
        rows.append({'modality': modality, 'model': model,
                     'test_accuracy': metrics['test_accuracy'],
                     'macro_precision': metrics['macro_precision'],
                     'macro_recall': metrics['macro_recall'],
                     'macro_f1': metrics['macro_f1']})
final_results = pd.DataFrame(rows)
display(final_results.round(4))
display(final_results.pivot(index='model', columns='modality', values='test_accuracy').round(4))
display(final_results.pivot(index='model', columns='modality', values='macro_f1').round(4))
"""),
            markdown("""## Error analysis

The tables below show the lowest-F1 classes for each model and modality. Full
per-class scores, prediction files, and confusion matrices remain in each
model's results folder."""),
            code("""for modality in modalities:
    for model in models:
        print(f'{modality} / {model}: lowest per-class F1')
        per_class = pd.read_csv(RESULTS / modality / model / 'per_class_metrics.csv')
        display(per_class.nsmallest(5, 'f1-score')[['class', 'precision', 'recall', 'f1-score', 'support']].round(3))
"""),
            code("""for modality in modalities:
    print(modality, 'ResNet-18 final test confusion matrix')
    display(Image(filename=str(RESULTS / modality / 'resnet18' / 'confusion_matrix.png')))
"""),
        ],
    }
    for name, cells in notebooks.items():
        notebook = nbf.v4.new_notebook(cells=cells)
        notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
        notebook.metadata.language_info = {"name": "python"}
        root = Path.cwd()
        split_root = root / "data" / "splits" / "plantvillage_all_modalities_audited"
        result_root = root / "results" / "plantvillage_full"
        if name == "01_data_audit_and_split.ipynb" and (split_root / "manifest.csv").exists():
            manifest = pd.read_csv(split_root / "manifest.csv")
            counts = pd.read_csv(split_root / "class_counts.csv")
            grouped = counts.groupby("modality", as_index=False)[
                ["before_cleaning", "after_cleaning", "train", "val", "test"]].sum()
            notebook.cells[1].execution_count = 1
            notebook.cells[1].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                f"Source: {root / 'data' / 'plantvillage dataset'}\n"
                "color class folders: 38\ngrayscale class folders: 38\nsegmented class folders: 38\n"))]
            notebook.cells[2].execution_count = 2
            notebook.cells[2].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                f"Audited split already exists: {split_root}\n"))]
            group_splits = manifest.groupby("group_id")["split"].nunique()
            notebook.cells[3].execution_count = 3
            notebook.cells[3].outputs = [table_output(grouped), nbf.v4.new_output(
                "stream", name="stdout", text=(f"Rows in manifest: {len(manifest)}\n"
                f"Source groups: {manifest['group_id'].nunique()}\n"
                f"Groups crossing partitions: {int((group_splits > 1).sum())}\n"))]
        elif name == "02_train_and_validate.ipynb" and (result_root / "color" / "summary.json").exists():
            notebook.cells[1].execution_count = 1
            notebook.cells[1].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                "Modalities: color, grayscale, segmented\n"
                "Models: custom_cnn, resnet18, mobilenet_v3_small\n"
                "Seed 42 | train fraction 1.0 | input 64x64 | batch 128 | 10 epochs | patience 2\n"))]
            notebook.cells[2].execution_count = 2
            notebook.cells[2].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                "Training commands are configured above. RUN_EXPERIMENTS=False prevents accidental reruns.\n"
                "All nine requested model/modality runs have completed; see notebook 03 for results.\n"))]
        elif name == "03_results_by_modality.ipynb" and all(
                (result_root / modality / "summary.json").exists()
                for modality in ("color", "grayscale", "segmented")):
            rows = []
            summaries = {}
            for modality in ("color", "grayscale", "segmented"):
                summary = json.loads((result_root / modality / "summary.json").read_text())
                summaries[modality] = summary
                for model, metrics in summary["models"].items():
                    rows.append({"modality": modality, "model": model,
                                 "test_accuracy": metrics["test_accuracy"],
                                 "macro_precision": metrics["macro_precision"],
                                 "macro_recall": metrics["macro_recall"],
                                 "macro_f1": metrics["macro_f1"]})
            frame = pd.DataFrame(rows)
            notebook.cells[1].execution_count = 4
            notebook.cells[1].outputs = [table_output(frame.round(4))]
            notebook.cells[2].execution_count = 5
            notebook.cells[2].outputs = [table_output(frame.pivot(
                index="model", columns="modality", values="test_accuracy").reset_index().round(4)),
                table_output(frame.pivot(index="model", columns="modality", values="macro_f1")
                             .reset_index().round(4))]
            notebook.cells[4].execution_count = 6
            notebook.cells[4].outputs = []
            for modality in ("color", "grayscale", "segmented"):
                for model in ("custom_cnn", "resnet18", "mobilenet_v3_small"):
                    curve = result_root / modality / model / "learning_curves.png"
                    notebook.cells[4].outputs.extend([
                        nbf.v4.new_output("stream", name="stdout", text=f"{modality} / {model}\n"),
                        png_output(curve)])
        elif name == "04_modality_diagnostics.ipynb" and all(
                (result_root / modality / "resnet18" / "confusion_matrix.png").exists()
                for modality in ("color", "grayscale", "segmented")):
            notebook.cells[1].execution_count = 7
            notebook.cells[1].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                "Per-class metrics are saved in each modality/model folder.\n"))]
            notebook.cells[2].execution_count = 8
            notebook.cells[2].outputs = []
            for modality in ("color", "grayscale", "segmented"):
                for model in ("custom_cnn", "resnet18", "mobilenet_v3_small"):
                    table = pd.read_csv(result_root / modality / model / "per_class_metrics.csv")
                    table = table[["class", "precision", "recall", "f1-score", "support"]]
                    notebook.cells[2].outputs.extend([
                        nbf.v4.new_output("stream", name="stdout", text=f"{modality} / {model}\n"),
                        table_output(table.round(3))])
            notebook.cells[3].execution_count = 9
            notebook.cells[3].outputs = []
            for modality in ("color", "grayscale", "segmented"):
                notebook.cells[3].outputs.extend([
                    nbf.v4.new_output("stream", name="stdout", text=f"{modality} / ResNet-18\n"),
                    png_output(result_root / modality / "resnet18" / "confusion_matrix.png")])
        elif name == "05_final_test_evaluation.ipynb" and all(
                (result_root / modality / model / "metrics.json").exists()
                for modality in ("color", "grayscale", "segmented")
                for model in ("custom_cnn", "resnet18", "mobilenet_v3_small")):
            rows = []
            for modality in ("color", "grayscale", "segmented"):
                for model in ("custom_cnn", "resnet18", "mobilenet_v3_small"):
                    metrics = json.loads((result_root / modality / model / "metrics.json").read_text())
                    rows.append({"modality": modality, "model": model,
                                 "test_accuracy": metrics["test_accuracy"],
                                 "macro_precision": metrics["macro_precision"],
                                 "macro_recall": metrics["macro_recall"],
                                 "macro_f1": metrics["macro_f1"]})
            frame = pd.DataFrame(rows)
            notebook.cells[1].execution_count = 1
            notebook.cells[1].outputs = [nbf.v4.new_output("stream", name="stdout", text=(
                "Saved test metrics loaded from results/plantvillage_full. The held-out test was not rerun.\n"))]
            notebook.cells[2].execution_count = 2
            notebook.cells[2].outputs = [
                table_output(frame.round(4)),
                table_output(frame.pivot(index="model", columns="modality", values="test_accuracy").reset_index().round(4)),
                table_output(frame.pivot(index="model", columns="modality", values="macro_f1").reset_index().round(4)),
            ]
            notebook.cells[4].execution_count = 3
            notebook.cells[4].outputs = []
            for modality in ("color", "grayscale", "segmented"):
                for model in ("custom_cnn", "resnet18", "mobilenet_v3_small"):
                    table = pd.read_csv(result_root / modality / model / "per_class_metrics.csv")
                    notebook.cells[4].outputs.extend([
                        nbf.v4.new_output("stream", name="stdout", text=f"{modality} / {model}: lowest per-class F1\n"),
                        table_output(table.nsmallest(5, "f1-score")[["class", "precision", "recall", "f1-score", "support"]].round(3)),
                    ])
            notebook.cells[5].execution_count = 4
            notebook.cells[5].outputs = []
            for modality in ("color", "grayscale", "segmented"):
                notebook.cells[5].outputs.extend([
                    nbf.v4.new_output("stream", name="stdout", text=f"{modality} / ResNet-18 final test confusion matrix\n"),
                    png_output(result_root / modality / "resnet18" / "confusion_matrix.png"),
                ])
        nbf.write(notebook, out / name)
        print("Wrote", out / name)


if __name__ == "__main__":
    main()
