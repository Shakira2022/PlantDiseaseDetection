# Work handoff

Updated 25 October 2026 (Africa/Johannesburg). The full-data training,
validation, and held-out test evaluations are complete. The current report and
notebook outputs use the audited shared split and full-data experiment.

## Shared multimodal split

- Active split: `data/splits/plantvillage_all_modalities_audited/`.
- Color, grayscale, and segmented trees each have train, validation, and test
  class folders.
- Manifest: 162,853 representation files; 50,770 connected source groups;
  zero source groups cross partitions.
- Color: 54,284 files (37,998/8,136/8,150 train/validation/test).
- Grayscale: 54,284 files (37,998/8,136/8,150).
- Segmented: 54,285 files (37,999/8,139/8,147).
- 63 duplicate files were excluded across the three modalities; no corrupt
  images were found.

## Full-data experiment

All nine runs completed ten epochs with seed 42, 64×64 inputs, batch size 128,
and CPU execution. Models: custom CNN, ImageNet-pretrained ResNet-18, and
ImageNet-pretrained MobileNetV3 Small. Test accuracy / macro F1:

| Modality | Custom CNN | ResNet-18 | MobileNetV3 Small |
|---|---:|---:|---:|
| Color | 0.9545 / 0.9417 | 0.9778 / 0.9722 | 0.9440 / 0.9275 |
| Grayscale | 0.8254 / 0.7825 | 0.9265 / 0.9102 | 0.8431 / 0.8088 |
| Segmented | 0.9028 / 0.8812 | 0.9756 / 0.9708 | 0.9291 / 0.9166 |

Run artifacts are under `results/plantvillage_full/`, including metrics,
per-class scores, predictions, confusion matrices, checkpoints, and curves.
The held-out test set is for final evaluation, not training or model selection.

## Submission files and remaining evidence

- Latest report: `docs/ITRI626_Requirements_Report_Final.docx` and matching
  `docs/ITRI626_Requirements_Report_Final.pdf`; requirement checklist:
  `docs/requirements_audit.md`. Section 7 discusses each of the nine final-test
  confusion matrices alongside its scores and common error pairs. The Word file was reopened successfully with
  LibreOffice. The older base-named report files are superseded.
- Notebook roles are separated: 01 covers audit/split, 02 training commands,
  03 learning curves, 04 per-class diagnostics, and 06 final metrics and
  confusion matrices. `plant_disease_results.ipynb` is a link-only overview.
- The nine-slide `docs/presentation_slides.pdf` contains the full-data results;
  its group-member line still needs confirmed names.
- The report figures come from notebook outputs: split/example figures from
  01, curves from 03, low-F1 class plots from 04, and comparison/matrices/error
  examples from 05. The matrices appear only in Notebook 5, not also in 04.
- The previous `docs/project_report.pdf` is a reduced-data, color-only report;
  submit the new ITRI626 report instead.
- Confirm the exact downloaded archive URL/version and its licence, add the
  third group member or lecturer approval for a different group size, and
  retain evidence of topic approval. These items cannot be inferred from the
  local experiment artifacts.

See `docs/requirements_audit.md` for the requirement-by-requirement status.
