# Skin-lesion image classification (educational ML project)

[![tests](https://github.com/ameniarouri-ops/skin-lesion/actions/workflows/tests.yml/badge.svg)](https://github.com/ameniarouri-ops/skin-lesion/actions/workflows/tests.yml)

A research/learning pipeline for binary classification of selected benign-labelled versus malignant-labelled dermoscopic images. It includes metadata parsing, patient/lesion-grouped train/validation/test splits, EfficientNet-B0 training, held-out metrics and a Streamlit demo.

> **Safety:** This is not a medical device, diagnostic system, screening tool or substitute for a dermatologist. Do not use it to assess real skin concerns. The score is not a calibrated probability.

## 1. Environment
Python 3.10+ is recommended. Install dependencies: `pip install -r requirements.txt`.

## 2. Dataset preparation
Obtain a research dataset from the [ISIC Archive](https://www.isic-archive.com/) or its [challenge data page](https://challenge.isic-archive.com/data/). Place JPEG files and a `metadata.csv` in a local `data/` folder. The CSV must contain `isic_id` and a supported diagnosis/label column (`benign_malignant`, `diagnosis_3`, `diagnosis_2`, `diagnosis_1`, or `diagnosis`). The loader maps a deliberately limited set of common diagnosis names; inspect `data_utils.py` and extend the mapping only after checking the dataset's official label definitions.

Review the license and attribution for **each image**. ISIC images can carry different CC0, CC-BY or CC-BY-NC licenses; use and cite each image according to its metadata. Do not assume the whole archive has one license.

## 3. Train and evaluate
```bash
python -m pytest -q
python train.py data --epochs 8 --batch-size 32
# Optional ImageNet initialization (may download weights):
python train.py data --pretrained
streamlit run app.py
```

The split groups by `patient_id`, falling back to `lesion_id`, then `isic_id`, to reduce identity leakage. If reliable patient identifiers are absent, the split cannot guarantee patient-level independence. The script saves the best validation-AUC model to `model.pt` and reports AUC, average precision, sensitivity and specificity on the held-out test split. Do not report metrics until a real dataset run completes; record dataset version, label rules, split counts, class balance, random seed and per-image licenses.

## Limitations and responsible interpretation
Dataset composition and image acquisition may not represent real-world populations or phone photographs. Skin-tone representation, class balance, label quality, duplicate images and patient metadata must be audited. A random grouped split is not external clinical validation. The current binary label mapping is intentionally narrow and may skip many ISIC diagnoses; verify every label against the dataset's own documentation before training. The demo is for dataset samples only, not patient use.

Unit tests cover group separation, basic sensitivity/specificity calculations and input validation. They do not test model training, dataset quality, clinical accuracy or deployment safety.
