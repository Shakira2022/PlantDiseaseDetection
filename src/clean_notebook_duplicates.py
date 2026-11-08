"""Remove repeated notebook outputs and give each workflow notebook one role."""

from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def md(source: str):
    return nbformat.v4.new_markdown_cell(source)


def code(source: str):
    return nbformat.v4.new_code_cell(source)


def read(name: str):
    return nbformat.read(NOTEBOOKS / name, as_version=4)


def write(name: str, notebook) -> None:
    nbformat.write(notebook, NOTEBOOKS / name)


def clean_audit() -> None:
    notebook = read("01_data_audit_and_split.ipynb")
    plot_cell = next(cell for cell in reversed(notebook.cells)
                     if cell.cell_type == "code"
                     and "display(IPyImage(filename=str(examples_plot)))" in cell.source)
    # Keep the audit/setup cells once, remove the obsolete report-generated
    # class montage and repeated copies of the same split/example plots.
    notebook.cells = notebook.cells[:5] + [plot_cell]
    write("01_data_audit_and_split.ipynb", notebook)


def clean_curves() -> None:
    notebook = read("03_results_by_modality.ipynb")
    curve_cell = next(cell for cell in notebook.cells
                      if cell.cell_type == "code" and "report_curve_figures =" in cell.source)
    notebook.cells = [
        md("""# 3. Training and validation curves

This notebook focuses on optimization behavior across the nine model and
representation runs. It displays each training-generated learning curve once.
Final held-out test metrics and confusion matrices are in Notebook 5; detailed
per-class test scores are in Notebook 4."""),
        code("""from pathlib import Path
ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'"""),
        md("## Learning curves for all models and representations"),
        curve_cell,
        md("""## Interpretation

Read training loss against validation loss to identify a widening generalization
gap. Validation accuracy shows how classification performance changes on the
separate validation split. These curves guide checkpoint selection; they do not
replace the held-out final test evaluation in Notebook 5."""),
    ]
    write("03_results_by_modality.ipynb", notebook)


def clean_diagnostics() -> None:
    old = read("04_modality_diagnostics.ipynb")
    per_class_cell = next(cell for cell in old.cells
                          if cell.cell_type == "code" and "per_class_metrics.csv" in cell.source)
    notebook = nbformat.v4.new_notebook(metadata=old.metadata)
    notebook.cells = [
        md("""# 4. Per-class test diagnostics

This notebook focuses on class-level precision, recall, F1, and support for all
nine model/representation runs. Overall final-test metrics and confusion
matrices are centralized in Notebook 5 so they are not repeated here."""),
        code("""from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image

ROOT = Path.cwd()
if not (ROOT / 'results').exists(): ROOT = ROOT.parent
RESULTS = ROOT / 'results' / 'plantvillage_full'
models = ('custom_cnn', 'resnet18', 'mobilenet_v3_small')
modalities = ('color', 'grayscale', 'segmented')
model_labels = {'custom_cnn': 'Custom CNN', 'resnet18': 'ResNet-18',
                'mobilenet_v3_small': 'MobileNetV3 Small'}
modality_labels = {'color': 'Color', 'grayscale': 'Grayscale',
                   'segmented': 'Segmented'}"""),
        md("## Per-class precision, recall, F1, and support"),
        per_class_cell,
        md("## Six lowest test-F1 classes for each model"),
        code("""report_figure_dir = ROOT / 'docs' / 'notebook_figures'
report_figure_dir.mkdir(parents=True, exist_ok=True)
for model in models:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharex=True)
    for ax, modality in zip(axes, modalities):
        per_class = pd.read_csv(RESULTS / modality / model / 'per_class_metrics.csv')
        bottom = per_class.nsmallest(6, 'f1-score')
        labels = [name.replace('___', '\\n').replace('_', ' ') for name in bottom['class']]
        ax.barh(range(len(bottom)), bottom['f1-score'], color='#bd5b4c')
        ax.set_yticks(range(len(bottom)), labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_title(modality_labels[modality])
        ax.set_xlabel('Test F1-score')
        ax.grid(axis='x', alpha=.2)
    fig.suptitle(f'Six lowest test-F1 classes — {model_labels[model]}', y=1.02)
    fig.tight_layout()
    figure_path = report_figure_dir / f'hard_classes_{model}.png'
    fig.savefig(figure_path, dpi=56)
    plt.close(fig)
    display(Image(filename=str(figure_path)))"""),
    ]
    write("04_modality_diagnostics.ipynb", notebook)


def clean_final_test() -> None:
    old = read("05_final_test_evaluation.ipynb")
    setup_cell = old.cells[1]
    matrix_cell = next(cell for cell in old.cells
                       if cell.cell_type == "code" and "source_path = RESULTS" in cell.source)
    notebook = nbformat.v4.new_notebook(metadata=old.metadata)
    notebook.cells = [
        md("""# 6. Final held-out test evaluation

This notebook reports the final test metrics and all nine confusion matrices
after training and validation have finished. It reads saved results; it does
not train, tune, or select checkpoints using the test set. Notebook 3 contains
learning curves; Notebook 4 contains detailed per-class scores."""),
        setup_cell,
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
display(final_results.round(4))"""),
        md("## Confusion matrices for all models and representations"),
        matrix_cell,
        md("## Test-score comparison and example predictions"),
        code("""import numpy as np
import matplotlib.pyplot as plt
from PIL import Image as PILImage

comparison = {modality: {model: json.loads((RESULTS / modality / model / 'metrics.json').read_text())
                         for model in models} for modality in modalities}
fig, axes = plt.subplots(1, 3, figsize=(10, 4.1), sharey=True)
for ax, modality in zip(axes, modalities):
    accuracy = [comparison[modality][model]['test_accuracy'] for model in models]
    macro_f1 = [comparison[modality][model]['macro_f1'] for model in models]
    positions = np.arange(len(models))
    width = .34
    ax.bar(positions - width / 2, accuracy, width, color='#087f5b', label='Accuracy')
    ax.bar(positions + width / 2, macro_f1, width, color='#2764a5', label='Macro F1')
    ax.set_title(modality.title())
    ax.set_xticks(positions, ['CNN', 'ResNet-18', 'MobileNetV3'], rotation=24, ha='right')
    ax.set_ylim(.65, 1.02)
    ax.grid(axis='y', alpha=.2)
axes[0].set_ylabel('Held-out test score')
axes[-1].legend(frameon=False, loc='lower right')
fig.suptitle('Test accuracy and macro F1 for all nine runs', y=1.02)
fig.tight_layout()
report_figure_dir = ROOT / 'docs' / 'notebook_figures'
report_figure_dir.mkdir(parents=True, exist_ok=True)
comparison_plot = report_figure_dir / 'model_comparison.png'
fig.savefig(comparison_plot, dpi=62)
plt.close(fig)
display(Image(filename=str(comparison_plot)))

panels = [PILImage.open(RESULTS / 'color' / 'resnet18' / name).convert('RGB')
          for name in ('correct_final_examples.png', 'incorrect_final_examples.png')]
height = 900
panels = [panel.resize((round(panel.width * height / panel.height), height),
                       PILImage.Resampling.LANCZOS) for panel in panels]
combined = PILImage.new('RGB', (panels[0].width + panels[1].width + 24, height), 'white')
combined.paste(panels[0], (0, 0))
combined.paste(panels[1], (panels[0].width + 24, 0))
if combined.width > 620:
    combined = combined.resize((620, round(combined.height * 620 / combined.width)),
                               PILImage.Resampling.LANCZOS)
prediction_examples = report_figure_dir / 'prediction_examples.png'
combined.save(prediction_examples, optimize=True)
display(Image(filename=str(prediction_examples)))"""),
    ]
    write("05_final_test_evaluation.ipynb", notebook)


def clean_integrated_overview() -> None:
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [md("""# Plant disease classification: notebook guide

This notebook is a navigation page for the final full-data experiment. Detailed
tables and figures live once in their focused workflow notebooks:

1. [Data audit and split](01_data_audit_and_split.ipynb) — source structure,
   cleaning, class examples, audited split counts, and leakage checks.
2. [Training and validation](02_train_and_validate.ipynb) — reproducible
   training commands and settings.
3. [Learning curves](03_results_by_modality.ipynb) — training and validation
   curves for all nine model/representation runs.
4. [Per-class diagnostics](04_modality_diagnostics.ipynb) — class-wise test
   precision, recall, F1, and the lowest-F1 classes.
5. [Final test evaluation](05_final_test_evaluation.ipynb) — overall test
   metrics, all nine confusion matrices, score comparison, and example errors.

ResNet-18 performed best among the evaluated configurations. Use Notebook 5
for the complete held-out metrics; this guide intentionally repeats no result
tables or plots.""")]
    write("plant_disease_results.ipynb", notebook)


def main() -> None:
    clean_audit()
    clean_curves()
    clean_diagnostics()
    clean_final_test()
    clean_integrated_overview()
    print("Removed repeated notebook sections and retained one source per figure set.")


if __name__ == "__main__":
    main()
