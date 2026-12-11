# Hybrid Quantum-Classical CNN (HQCNN) for Pneumonia Detection

End-to-end **Hybrid Quantum-Classical Convolutional Neural Network (HQCNN)** for binary chest X-ray pneumonia classification (`NORMAL` vs `PNEUMONIA`) using **PyTorch** and **PennyLane**, trained on a **Google Colab T4 GPU**.

![HQCNN Training, Validation, and Test Confusion Matrix](results/hqcnn_results.png)

## Architecture Overview

1. **Classical Backbone**: Pretrained `ResNet-18` (early layers frozen, `layer4` unfrozen) with its final fully connected layer replaced by a 4-feature linear projection and scaled `tanh` activation ($\pi \cdot \tanh(\cdot) \in [-\pi, \pi]$).
2. **Quantum Layer**: 4-qubit PennyLane `QNode` on `default.qubit` (`wires=4`) using `AngleEmbedding` (`RY` rotations), 2-layer `StronglyEntanglingLayers`, and `PauliZ` expectation values (`qml.expval(qml.PauliZ(i))`) wrapped in `qml.qnn.TorchLayer`.
   - `HQCNN.to()` keeps `self.q_layer` on CPU for `default.qubit` while keeping `self.backbone` and `self.classifier` on CUDA, casting `q_in.cpu()` into `self.q_layer` and moving `q_out` back to `q_in.device` / `q_in.dtype`.
3. **Classifier Head**: Linear layer mapping the 4 quantum expectation values to a binary logit.

## Dataset & Preprocessing

- **Dataset**: Kaggle Chest X-Ray Pneumonia (`paultimothymooney/chest-xray-pneumonia`) via `kagglehub` (with Google Drive fallback).
- **Preprocessing**: `224x224` RGB resize, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), and light training augmentations (`RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=10)`).
- **Class Imbalance**: Handled via `BCEWithLogitsLoss(pos_weight=num_normal / num_pneumonia)`.

## Training & Evaluation Results

- **Optimizer & Schedule**: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) with `CosineAnnealingLR` (`T_max=10`, `eta_min=1e-5`) for 10 epochs.
- **Checkpoint**: Best model saved to `best_hqcnn_pneumonia.pt` based on validation F1-score.
- **10-Epoch Training/Validation Behavior**:
  - Train Loss dropped steadily to ~`0.04`, while Val Loss spiked around Epoch 7 before ending near ~`0.39`.
  - Train F1 reached ~`0.99`, while Val F1 peaked at `1.0` around Epoch 6 and ended near ~`0.89`.

### Test Set Results (`n = 624`)

Computed from the test confusion matrix:

| Metric | Value |
| :--- | :--- |
| **Accuracy** | `0.9006` (562 / 624) |
| **Precision (`PNEUMONIA`)** | `0.8761` (382 / 436) |
| **Recall (`PNEUMONIA`)** | `0.9795` (382 / 390) |
| **F1-Score (`PNEUMONIA`)** | `0.9249` |

### Test Confusion Matrix

| | Predicted `NORMAL` | Predicted `PNEUMONIA` |
| :--- | :---: | :---: |
| **True `NORMAL`** | 180 | 54 |
| **True `PNEUMONIA`** | 8 | 382 |

## Reproduction

1. Open `hqcnn_pneumonia.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Run **Runtime → Run all** to install dependencies, download the dataset, train for 10 epochs, save `best_hqcnn_pneumonia.pt`, and generate the evaluation plots.

![alt text](image.png)