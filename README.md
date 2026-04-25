# Symmetry-Aware Brain MRI Triage Network

A PyTorch-based MRI classification and uncertainty-aware triage system for brain tumor detection. This repository implements a symmetry-aware model that combines contralateral attention with global context and Monte Carlo dropout uncertainty estimation.

## Project Overview

The goal is to classify brain MRI scans into one of four categories:
- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

The model is designed for medical triage, producing both predictions and uncertainty measures so low-confidence or high-entropy cases can be deferred for radiologist review.

## Key Features

- ResNet-18 backbone with ImageNet pretraining support
- Custom contralateral attention module comparing left/right brain halves
- Global context branch to preserve central lesion information
- Attention-based region aggregation for interpretability
- MC Dropout during inference to compute confidence, variance, and entropy
- Triage decision logic for model acceptance or radiologist referral

## Repository Structure

```
brain_tumor_mri_scanmodel/
├── best_kaggle_symmetry_triage_model.pth
├── config.py
├── dataset.py
├── model.py
├── train.py
├── main.py
├── inference.py
├── triage.py
├── uncertainty.py
├── requirements.txt
├── implementation_guide.html
├── README.md
├── Testing/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Training/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

## Dataset

This repository expects the Kaggle brain tumor MRI dataset in the following layout:

```
Training/
  glioma/
  meningioma/
  notumor/
  pituitary/
Testing/
  glioma/
  meningioma/
  notumor/
  pituitary/
```

Update `CFG.data_root` in `config.py` to point to the dataset root directory.

## Installation

Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

Dependencies:
- torch
- torchvision
- scikit-learn
- numpy
- Pillow
- matplotlib

> On Windows, if DataLoader multiprocessing causes issues, `config.py` already sets `num_workers = 0`.

## Configuration

Important configuration values live in `config.py` via the `CFG` class:
- `data_root`: local dataset root
- `train_dir`, `test_dir`: dataset folders
- `img_size`: image size used for training and evaluation (`256`)
- `batch_size`: batch size
- `epochs`: number of training epochs
- `lr`: learning rate
- `weight_decay`: weight decay for AdamW
- `dropout`: dropout rate in the classifier
- `val_split`: validation fraction from the Training folder
- `device`: automatically uses `cuda` if available
- `mc_samples`: number of stochastic forward passes for uncertainty
- `confidence_threshold`, `entropy_threshold`: triage thresholds
- `use_imagenet_weights`: whether to use pretrained ResNet weights

## Model Architecture

The model is defined in `model.py` as `SymmetryAwareTriageNet` and includes:

- `ResNetFeatureEncoder`: ResNet-18 feature extractor without the final classifier head
- `ContralateralAttention`: splits the feature map left/right and attends to mirrored anatomical regions
- `GlobalContextBranch`: preserves broad image context
- `FeatureFusion`: merges asymmetry-aware and global context features
- `InformativeRegionAggregator`: computes region importance and produces an attention map
- `classifier`: final fully connected head producing logits for 4 classes

## Data Preprocessing

Data preparation is handled in `dataset.py`:
- `CropBlackMargins` removes black borders from MRI scans
- training augmentation includes mild rotation and color jitter
- evaluation uses only cropping, resizing, and normalization
- `build_loaders()` creates train/validation/test split and DataLoaders

## Training

Training is orchestrated by `main.py`:
- builds data loaders with `build_loaders(cfg)`
- creates the model with `SymmetryAwareTriageNet`
- trains with `train_one_epoch()` and validates with `evaluate()`
- saves the checkpoint with the best validation macro F1 score to `best_kaggle_symmetry_triage_model.pth`
- final test evaluation is performed after training

### Run training

```bash
python main.py
```

## Inference and Uncertainty

Inference is supported by `inference.py` using MC Dropout:
- `build_inference_transform()` applies the same preprocessing as evaluation
- `predict_single_image(image_path, model_path)` loads a stored checkpoint
- `mc_dropout_predict()` performs `cfg.mc_samples` stochastic passes
- returns predicted class, confidence, entropy, variance, and attention map

### Triage decision logic

Defined in `triage.py`:
- If confidence < `cfg.confidence_threshold` ➜ `defer_for_radiologist_review`
- If entropy > `cfg.entropy_threshold` ➜ `defer_for_radiologist_review`
- Otherwise ➜ `accept_model_prediction`

## Example inference

```python
from inference import predict_single_image

result = predict_single_image(
    image_path=r"path/to/Testing/glioma/Te-gl_0010.jpg",
    model_path="best_kaggle_symmetry_triage_model.pth",
)
print(result)
```

Sample output structure:

```json
{
  "predicted_class": "glioma",
  "confidence": 0.9231,
  "entropy": 0.2375,
  "variance": 0.0027,
  "triage_decision": "accept_model_prediction"
}
```

## Evaluation Results

Final model evaluation produced strong performance on the held-out test data.

### Visual results

![Normalized Confusion Matrix](confusion_matrix.png)

*Normalized confusion matrix for the four tumor classes.*

![Per-class Precision / Recall / F1](classification_metrics.png)

*Per-class precision, recall, and F1-score plot.*

### Per-class performance

- `glioma`
  - Precision: ~0.98
  - Recall: ~0.82
  - F1-score: ~0.90
- `meningioma`
  - Precision: ~0.91
  - Recall: ~0.97
  - F1-score: ~0.94
- `notumor`
  - Precision: ~0.90
  - Recall: ~0.99
  - F1-score: ~0.95
- `pituitary`
  - Precision: ~0.99
  - Recall: ~0.99
  - F1-score: ~0.99

### Confusion matrix summary

- Most classes show near-perfect normalization on the diagonal
- `glioma` has the largest confusion with `meningioma` and `notumor`
- `meningioma`, `notumor`, and `pituitary` are each correctly predicted at or above 97% normalized recall

These metrics indicate the model is generally reliable while still benefiting from uncertainty-based triage for ambiguous or borderline cases.
