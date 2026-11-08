# Plant disease image classification

This project classifies PlantVillage leaf images into the 38 crop and disease
categories encoded by the dataset's class-folder names. The goal is a
reproducible comparison of a small CNN baseline, ResNet-18, and MobileNetV3
Small, including two ImageNet-pretrained transfer-learning models.

## Dataset and attribution

The workspace contains three representations of the same PlantVillage source
images: `color`, `grayscale`, and `segmented`. Each class label comes from the
folder name, which combines plant and health/disease. The current workflow
audits all three representations and assigns matching source-image UUIDs to
the same train, validation, or test partition. Models are trained separately
for each representation so their results can be compared fairly.

The project used the Kaggle PlantVillage Dataset listing:
https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
The listing states the CC BY-NC-SA 4.0 licence. The exact archive version
identifier was not retained. Follow the listed licence and attribution terms
when sharing images or derived material. The dataset is attributed to
Mohanty, Hughes, and Salathé, “Using Deep Learning for Image-Based Plant
Disease Detection,” *Frontiers in Plant Science* 7 (2016),
[doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).
The source repository is [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset).

Labels are inherited from the provided class folders. The preparation script
checks image readability and duplicates; it does not independently diagnose
leaf diseases. No labels were automatically changed. No corrupted images were
found; 21 byte-identical duplicate files were excluded. `class_counts.csv` and
`excluded_files.csv` provide per-class before/after counts and exclusion
details. Because the original archive does not include expert re-annotation,
the labels have not been independently validated by a plant pathologist.

## Dataset preparation and split records

The full image dataset is not included in this submission archive because of
its size. Download it from the Kaggle PlantVillage Dataset listing above and
retain its class-folder labels. The archived `manifest.csv` records the exact
relative image path, representation, class, and train/validation/test assignment
used for the reported experiments. `class_counts.csv` and `excluded_files.csv`
record audited counts and exclusions. The original image files must be available
to materialize or rerun the experiments; they are not inside this archive.

The working project stores the three image representations under
`data/splits/plantvillage_all_modalities_audited/{color,grayscale,segmented}/`
with `train`, `val`, and `test` partitions. `src/split_dataset.py` is a simple
color-only split utility; the submitted manifest is the record for the audited
three-representation experiment.

## Training and evaluation

```bash
TORCH_HOME=models/torch_cache \
  .venv/bin/python src/train_models.py --modality color --output results/plantvillage_full \
  --epochs 10 --patience 2 --batch-size 128 --image-size 64 --train-fraction 1.0 --defer-test
```

Use `--modality grayscale` or `--modality segmented` to run the same model
comparison on another representation. Outputs are separated under
`results/plantvillage_full/<modality>/`.

To continue an interrupted run on this or another machine, sync the project
folder including `results/plantvillage_full/<modality>/<model>/last.pt`, then rerun
the same command with `--resume`. New `last.pt` checkpoints store the model,
optimizer, scheduler, epoch history, early-stopping state, and random states.
Older runs that only have `best.pt` can warm-start from those weights, but their
optimizer state cannot be recovered.
Model weights are not included in this submission archive. Torchvision downloads
the official pretrained weights when needed; set `TORCH_HOME=models/torch_cache`
from the project root to keep its cache there.

The final experiment uses 100% of each training split for each model and
modality. Validation and test use their complete, separate splits. The script
uses seed 42, 64×64 RGB
inputs, ImageNet normalization, training-only horizontal/vertical flips and
±15° rotations, weighted cross-entropy, AdamW, ReduceLROnPlateau, and early
stopping by validation loss. The pretrained models use the official torchvision
ImageNet-1K default weights. The test set is evaluated after selecting the best
validation checkpoint.

Outputs are written to `results/plantvillage_full/`: per-model checkpoints, training
curves, test predictions, class metrics, confusion matrices, and a model
comparison table. Training and validation sets are used for fitting and model
selection; test metrics are held out until final evaluation.

The accompanying notebooks provide executed split audits, training curves,
per-class diagnostics, and held-out test results. The editable report and its
submission PDF are `docs/ITRI626_Requirements_Report_Demo_Evidence.docx` and
`docs/ITRI626_Requirements_Report_Demo_Evidence.pdf`. The nine-slide
`docs/presentation_slides.pdf` contains the model comparison.

To regenerate the report from the saved analysis outputs:

```bash
MPLCONFIGDIR=/tmp/plantvillage_report_mpl .venv/bin/python src/create_requirements_report.py
libreoffice --headless --convert-to 'docx:Office Open XML Text' --outdir docs docs/ITRI626_Requirements_Report_Demo_Evidence.html
libreoffice --headless --convert-to pdf --outdir docs docs/ITRI626_Requirements_Report_Demo_Evidence.html
```

## Software

For the current split verification, training progress, and machine-to-machine
handoff instructions, see [`docs/work_status.md`](docs/work_status.md).

The run uses Python 3.14.4, PyTorch 2.14.1+cpu, and torchvision 0.29.1+cpu in
the provided `.venv`. The environment has no CUDA GPU. Install dependencies
consistent with these versions if recreating the run elsewhere.

## LeafLens web application

`app/` contains a React, TypeScript, and Tailwind CSS interface with a FastAPI
inference service. It uses the final full-data Color ResNet-18 checkpoint to
classify an uploaded leaf image as one of the 38 PlantVillage crop-condition
classes, report confidence, and identify a predicted healthy or disease label.

See [`app/README.md`](app/README.md) for the API and web-interface start
commands. The interface is an academic demonstration trained on controlled
PlantVillage images; it is not a field diagnostic or professional agricultural
advice.
