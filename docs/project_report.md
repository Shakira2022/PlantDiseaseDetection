# Plant Leaf Disease Classification with Deep Learning

**ITRI626 Practical Project**  
**Group members:** [Add the names of all three members]  
**Date:** 19 October 2026

## Abstract

This project compares three image-classification families on 38 PlantVillage crop and health-condition classes: a small custom convolutional neural network (CNN), ImageNet-pretrained ResNet-18, and ImageNet-pretrained MobileNetV3 Small. We prepared 54,305 color images, excluded 21 byte-identical duplicates, grouped related images before a seeded 70/15/15 train/validation/test split, and evaluated all models on the same held-out test set. Because the available machine has no GPU, the run used a seeded, per-class 10% subset of training images (3,801 images), 64×64 inputs, and five epochs. ResNet-18 performed best, with 85.1% test accuracy and 0.811 macro F1. These are preliminary results on controlled-background images and a constrained training setup; they should not be interpreted as evidence of field performance.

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

The color subset contained 54,305 files before cleaning. The script confirmed that image files could be decoded while producing difference hashes. It removed 21 byte-identical copies; it found no unreadable images. No irrelevant or uncertain-label images were flagged automatically, and folder-derived labels were preserved. The cleaning decisions are listed in `data/legacy_splits/plantvillage_color_audited/excluded_files.csv`.

Counts varied from 152 images in `Potato___healthy` to 5507 in `Orange___Haunglongbing_(Citrus_greening)` (about 36.2:1), so the dataset is imbalanced. Training used class-weighted cross-entropy, with weights calculated from the sampled training data. We did not rebalance validation or test data.

To reduce leakage, only the color representation was used. The split script keeps files with a shared PlantVillage UUID, an identical SHA-256 hash, or a difference-hash Hamming distance of at most four in the same connected group. These groups are assigned as a unit with seed 42 using a class-aware allocation close to 70/15/15. The method captures known UUID identity and exact/visually near-identical images; its perceptual-hash threshold is a heuristic, so it cannot guarantee detection of every semantic related-image pair. The split manifest records every file, class, group, split, UUID, and hash.

After cleaning, 54,284 images were partitioned: 37,998 train, 8,136 validation, and 8,150 test. The class distribution is recorded below and in `class_counts.csv`.

| Class label | Before cleaning | After cleaning | Train | Validation | Test | ResNet precision | ResNet recall | ResNet F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple___Apple_scab | 630 | 630 | 441 | 94 | 95 | 0.653 | 0.695 | 0.673 |
| Apple___Black_rot | 621 | 621 | 435 | 93 | 93 | 0.852 | 0.806 | 0.829 |
| Apple___Cedar_apple_rust | 275 | 275 | 193 | 41 | 41 | 0.625 | 0.610 | 0.617 |
| Apple___healthy | 1645 | 1638 | 1146 | 246 | 246 | 0.831 | 0.841 | 0.836 |
| Blueberry___healthy | 1502 | 1502 | 1052 | 225 | 225 | 0.812 | 0.978 | 0.887 |
| Cherry_(including_sour)___Powdery_mildew | 1052 | 1052 | 736 | 158 | 158 | 0.966 | 0.905 | 0.935 |
| Cherry_(including_sour)___healthy | 854 | 854 | 598 | 128 | 128 | 0.899 | 0.906 | 0.903 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 513 | 513 | 359 | 77 | 77 | 0.596 | 0.727 | 0.655 |
| Corn_(maize)___Common_rust_ | 1192 | 1192 | 834 | 179 | 179 | 0.973 | 0.989 | 0.981 |
| Corn_(maize)___Northern_Leaf_Blight | 985 | 985 | 689 | 148 | 148 | 0.824 | 0.730 | 0.774 |
| Corn_(maize)___healthy | 1162 | 1162 | 814 | 174 | 174 | 0.972 | 1.000 | 0.986 |
| Grape___Black_rot | 1180 | 1180 | 826 | 177 | 177 | 0.731 | 0.893 | 0.804 |
| Grape___Esca_(Black_Measles) | 1383 | 1383 | 968 | 207 | 208 | 0.892 | 0.798 | 0.843 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 1076 | 1076 | 753 | 161 | 162 | 0.942 | 0.901 | 0.921 |
| Grape___healthy | 423 | 423 | 296 | 63 | 64 | 0.884 | 0.953 | 0.917 |
| Orange___Haunglongbing_(Citrus_greening) | 5507 | 5507 | 3855 | 826 | 826 | 0.982 | 0.983 | 0.982 |
| Peach___Bacterial_spot | 2297 | 2297 | 1608 | 344 | 345 | 0.970 | 0.852 | 0.907 |
| Peach___healthy | 360 | 360 | 252 | 54 | 54 | 0.718 | 0.944 | 0.816 |
| Pepper,_bell___Bacterial_spot | 997 | 997 | 698 | 149 | 150 | 0.751 | 0.887 | 0.813 |
| Pepper,_bell___healthy | 1478 | 1478 | 1034 | 222 | 222 | 0.809 | 0.878 | 0.842 |
| Potato___Early_blight | 1000 | 1000 | 700 | 150 | 150 | 0.916 | 0.940 | 0.928 |
| Potato___Late_blight | 1000 | 1000 | 700 | 150 | 150 | 0.804 | 0.793 | 0.799 |
| Potato___healthy | 152 | 152 | 106 | 23 | 23 | 0.417 | 0.870 | 0.563 |
| Raspberry___healthy | 371 | 371 | 260 | 55 | 56 | 0.893 | 0.893 | 0.893 |
| Soybean___healthy | 5090 | 5090 | 3563 | 763 | 764 | 0.957 | 0.910 | 0.933 |
| Squash___Powdery_mildew | 1835 | 1835 | 1285 | 275 | 275 | 0.969 | 0.920 | 0.944 |
| Strawberry___Leaf_scorch | 1109 | 1109 | 776 | 166 | 167 | 0.937 | 0.982 | 0.959 |
| Strawberry___healthy | 456 | 456 | 319 | 68 | 69 | 0.805 | 0.899 | 0.849 |
| Tomato___Bacterial_spot | 2127 | 2127 | 1489 | 319 | 319 | 0.822 | 0.737 | 0.777 |
| Tomato___Early_blight | 1000 | 1000 | 700 | 150 | 150 | 0.417 | 0.520 | 0.463 |
| Tomato___Late_blight | 1909 | 1901 | 1331 | 285 | 285 | 0.768 | 0.628 | 0.691 |
| Tomato___Leaf_Mold | 952 | 952 | 666 | 143 | 143 | 0.572 | 0.692 | 0.627 |
| Tomato___Septoria_leaf_spot | 1771 | 1771 | 1240 | 265 | 266 | 0.763 | 0.485 | 0.593 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1676 | 1676 | 1173 | 251 | 252 | 0.654 | 0.802 | 0.720 |
| Tomato___Target_Spot | 1404 | 1404 | 983 | 210 | 211 | 0.800 | 0.550 | 0.652 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5357 | 5357 | 3750 | 803 | 804 | 0.914 | 0.930 | 0.922 |
| Tomato___Tomato_mosaic_virus | 373 | 373 | 261 | 56 | 56 | 0.505 | 0.893 | 0.645 |
| Tomato___healthy | 1591 | 1585 | 1109 | 238 | 238 | 0.943 | 0.908 | 0.925 |


<div class="page-break"></div>

## 4. Representative images and preprocessing

Figure 1 shows one training example from each class. The data are centered leaf photographs on relatively plain backgrounds. We resized RGB images to 64×64 pixels, converted them to tensors, and normalized channels with ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Evaluation used resizing and normalization only.

![One representative training image per class](../results/plantvillage/representative_examples.png)

Training-only augmentation used horizontal flips, vertical flips, and rotations up to ±15°. Leaves can be viewed in varying orientations, so these transformations are plausible. Validation and test images were never augmented. Resizing to 64×64 is a compute-driven compromise and may remove small visual disease cues.

## 5. Models and transfer learning

1. **Custom CNN:** four convolutional blocks with batch normalization, ReLU, max pooling, and adaptive average pooling, followed by a dropout layer and 38-class output. This is the from-scratch baseline.
2. **ResNet-18:** residual CNN initialized with torchvision `ResNet18_Weights.DEFAULT` (ImageNet-1K V1). The final fully connected layer was replaced with a 38-class layer; the network was fine-tuned end to end.
3. **MobileNetV3 Small:** mobile inverted-bottleneck CNN initialized with torchvision `MobileNet_V3_Small_Weights.DEFAULT` (ImageNet-1K V1). The final classifier layer was replaced and the network was fine-tuned end to end.

The pretrained weights were downloaded from the official torchvision model releases. The custom CNN, ResNet, and MobileNet represent three different architecture families, and both pretrained models satisfy the transfer-learning requirement.

<div class="page-break"></div>

## 6. Experimental setup and reproducibility

All models used the same seeded split and the same deterministic class-stratified 10% sample of its training partition: 3,801 of 37,998 available training images. The 8,136 validation images and 8,150 test images were used in full for every model. This reduced training sample was necessary because the available environment has no CUDA GPU; it limits the strength of conclusions and is a reason to repeat the experiment on GPU with the full training split.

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

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| custom_cnn | 0.638 | 0.625 | 0.608 | 0.549 |
| resnet18 | 0.851 | 0.804 | 0.832 | 0.811 |
| mobilenet_v3_small | 0.383 | 0.370 | 0.363 | 0.324 |


ResNet-18 was the strongest model in this run at 85.1% accuracy and 0.811 macro F1. The custom CNN reached 63.8% accuracy but lower macro F1 (0.549). MobileNetV3 Small reached 38.3% accuracy and 0.324 macro F1 after five epochs. It was still improving at the final epoch, so this comparison reflects the specified short CPU run rather than each architecture's maximum achievable performance.

<div class="page-break"></div>

## 8. Learning curves and per-class performance

Figure 2 contains training loss, validation loss, and validation accuracy for each model. Training and validation loss decreased in this run. The best checkpoint for each model was saved according to validation loss; the separate test set was not used to select an epoch.

![Custom CNN learning curves](../results/plantvillage/custom_cnn/learning_curves.png)

![ResNet-18 learning curves](../results/plantvillage/resnet18/learning_curves.png)

![MobileNetV3 Small learning curves](../results/plantvillage/mobilenet_v3_small/learning_curves.png)

The complete per-class precision, recall, and F1 reports for every model are stored in each model's `metrics.json`; the ResNet-18 per-class table is in `per_class_metrics.csv`. ResNet-18's strongest class was `Corn_(maize)___healthy` (F1 0.986); its weakest was `Tomato___Early_blight` (F1 0.463), showing that aggregate accuracy hides difficult categories.

<div class="page-break"></div>

## 9. Confusion matrix and error analysis

Figure 3 shows the ResNet-18 confusion matrix. The largest observed off-diagonal counts included similar-looking disease categories:

| True class | Predicted class | Count |
|---|---|---:|
| Tomato___Target_Spot | Tomato___Spider_mites Two-spotted_spider_mite | 59 |
| Tomato___Septoria_leaf_spot | Tomato___Leaf_Mold | 43 |
| Grape___Esca_(Black_Measles) | Grape___Black_rot | 40 |
| Tomato___Bacterial_spot | Tomato___Early_blight | 36 |
| Corn_(maize)___Northern_Leaf_Blight | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 35 |
| Tomato___Late_blight | Tomato___Early_blight | 25 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | Corn_(maize)___Northern_Leaf_Blight | 19 |
| Tomato___Early_blight | Tomato___Late_blight | 18 |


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
