# LeafLens web application

LeafLens is a local web application that uses the final full-data **Color
ResNet-18** checkpoint from this project. It accepts a leaf image and returns
the predicted PlantVillage crop-condition class, confidence, and top three
matches.

## Start the API

From the project root:

```bash
.venv/bin/python -m pip install -r app/api/requirements.txt
TORCH_HOME=models/torch_cache .venv/bin/python -m uvicorn app.api.main:app --reload --port 8000
```

The API loads `results/plantvillage_full/color/resnet18/best.pt`. Keep that
checkpoint and `results/plantvillage_full/color/experiment_config.json` in
place.

## Start the web interface

In another terminal:

```bash
cd app/web
npm install
npm run dev
```

Open the local address printed by Vite, normally `http://localhost:5173`.

Set `VITE_API_URL` if the API runs at a different address. The interface is an
academic demonstration trained on controlled PlantVillage images; it is not a
field diagnostic or professional agricultural advice.

## Feedback and retraining

The **Correct** button saves the uploaded image under its predicted class. The
**Wrong** button requires a confirmed class from the 38 labels and saves the
image under that class. These files are kept in `data/user_feedback/confirmed/`
and do not immediately change a prediction or its confidence.

The app header's **Train model** button opens the training panel. Choose either
confirmed user feedback or the PlantDoc field dataset. The PlantDoc
images are already downloaded in class folders under
`data/external/plantdoc/PlantDoc-Dataset-master/`. Matching PlantDoc classes
are mapped to the model's 38 PlantVillage labels. PlantDoc's `train` folder
is used only for training. If it provides a validation folder, that is
evaluated alongside the original validation split; otherwise validation uses
the original split. After training, the original held-out test split and
PlantDoc's own `test` split (when present) are evaluated separately.

Both choices fine-tune from the saved model using the complete original
training split plus the selected images. Validation and held-out PlantVillage
test splits remain unchanged. The app saves `last.pt` after every epoch and
updates `best.pt` when validation loss improves.

Completed epochs appear as checkpoint markers in the training progress bar.
**Continue from checkpoint** restores the latest completed epoch's model and
optimizer state, then runs the number of additional epochs selected in the
panel. If the process stops during an epoch, that unfinished epoch is repeated
from the prior completed checkpoint; partial batches are not checkpointed.
After each successful epoch checkpoint, confirmed-feedback and PlantDoc
training images are moved into their mapped `color/train/<class>/` folders.
Their original source test images are never moved, and an ingestion CSV records
the original path, destination, class, checkpoint, and file hash. This makes
the source folders show only images that have not yet been ingested.
Confirmed-feedback JSON sidecars remain as provenance records and are updated
to point at the image's new training-split path.

The **Stop training** action asks for confirmation and stops at a safe batch or
checkpoint boundary. Changes since the last completed checkpoint are discarded;
the GUI offers resume after a stopped, interrupted, or failed run. Starting a
new run uses a fresh optimizer and the best saved model weights.

The training panel reports loss, accuracy, and confidence during training,
then performance on the untouched original test split and (for PlantDoc) its
separate test split. A feedback fit check is not an independent test score
because those images were included during training. This is supervised
classification using cross-entropy loss, not reinforcement learning; the UI
does not invent reward values. The ResNet-18 architecture uses ReLU activations
in its hidden layers.

The GUI runs this fine-tuning workflow. To run it manually instead, create a
new split that adds only confirmed feedback images to the training partition.
Its validation and test partitions remain unchanged:

```bash
.venv/bin/python src/prepare_feedback_split.py
TORCH_HOME=models/torch_cache .venv/bin/python src/train_models.py \
  --data data/splits/plantvillage_color_with_feedback --modality color \
  --output results/plantvillage_feedback --models resnet18 \
  --epochs 10 --patience 2 --batch-size 128 --image-size 64 \
  --train-fraction 1.0 --defer-test
```

Review the new model on validation data before running its final test
evaluation. Keep the original `results/plantvillage_full/` result unchanged as
the reproducible baseline.
