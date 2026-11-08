# PlantDoc external dataset

The original PlantDoc classification dataset is downloaded here:

- `plantdoc-dataset.zip` is the source archive.
- `PlantDoc-Dataset-master/train/` and `test/` contain images already sorted
  into class folders.

The dataset has 28 image-folder classes across multiple plants. LeafLens maps
the matching PlantDoc class folders to the model's existing PlantVillage
labels when PlantDoc is selected in the training screen. PlantDoc's original
test folders remain separate and are used for an external evaluation. The
archive and extracted images are kept in place after training.

Source: [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset)

License: [Creative Commons Attribution 4.0](https://github.com/pratikkayal/PlantDoc-Dataset/blob/master/LICENSE.txt)

Paper: Singh et al., “PlantDoc: A Dataset for Visual Plant Disease Detection,”
[arXiv:1911.10317](https://arxiv.org/abs/1911.10317).
