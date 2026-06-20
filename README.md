# Traffic Sign Detection using Deep Learning (CNN)
**Project Ref:** PRAICP-1002-TrafSignDetc · DataMites AI Capstone  
**Domain:** Computer Vision · Autonomous Systems · Multi-Class Image Classification  
**Framework:** TensorFlow / Keras · OpenCV

---

## Project Summary

Built a CNN pipeline to classify **43 categories of German traffic signs** from the GTSRB benchmark — a real-world computer vision challenge directly applicable to **autonomous driving** and **ADAS (Advanced Driver Assistance Systems)**.

This project extends binary classification (PRAICP-1001) to full multi-class recognition with 43 output classes, categorical cross-entropy loss, softmax activation, and Top-K accuracy analysis.

---

## Results

| Metric | Value |
|---|---|
| **Validation Accuracy (Top-1)** | **97.35%** |
| Top-2 Accuracy | 98.64% |
| **Top-3 Accuracy** | **99.11%** |
| Top-5 Accuracy | 99.44% |
| Overall Weighted F1 | 0.97 |
| Classes | 43 |

**Selected per-class highlights:**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Speed limit 50 | 1.00 | 1.00 | 1.00 |
| Stop | 0.98 | 0.98 | 0.98 |
| Keep right | 0.95 | 0.98 | 0.96 |
| No passing | 1.00 | 1.00 | 1.00 |
| Priority road | 0.99 | 0.96 | 0.98 |

> **99.11% Top-3 accuracy** means the correct sign is within the model's top 3 predictions for virtually every image — production-level performance for a real-time sign recognition system.

---

## Dataset

- **Source:** GTSRB (German Traffic Sign Recognition Benchmark) via DataMites
- **Total images:** 39,209 training images across 43 classes
- **Split:** 80% train (31,368) · 20% validation (7,841)
- **Class imbalance:** Min 210 images (rare signs) to Max 2,250 (Speed limit 50)

```
traffic_dataset/Train/
├── 0/   (Speed limit 20 — 210 images)
├── 1/   (Speed limit 30 — 2,220 images)
├── 2/   (Speed limit 50 — 2,250 images)
├── ...
└── 42/  (End no passing >3.5t — 240 images)
```

---

## Model Architecture

3-block CNN with BatchNormalization and **Softmax output** — **1,482,315 trainable parameters**

```
Input: 32×32×3 RGB traffic sign image
│
├── Block 1: Conv2D(32)×2 + BN + MaxPool(2×2) + Dropout(0.25)
├── Block 2: Conv2D(64)×2 + BN + MaxPool(2×2) + Dropout(0.25)
├── Block 3: Conv2D(128)×2 + BN + MaxPool(2×2) + Dropout(0.35)
│
├── Flatten
├── Dense(512, ReLU) + BN + Dropout(0.50)
├── Dense(256, ReLU) + Dropout(0.40)
└── Output: Dense(43, Softmax) → probability across 43 sign classes
```

---

## Binary vs Multi-Class: Key Differences

| Aspect | Gender Detection (1001) | Traffic Signs (1002) |
|---|---|---|
| Output neurons | 1 | **43** |
| Output activation | Sigmoid | **Softmax** |
| Loss function | Binary Cross-Entropy | **Categorical Cross-Entropy** |
| Label encoding | Single value (0/1) | **One-hot vector** |
| Additional metric | AUC | **Top-K Accuracy** |

---

## Critical Domain Decision: No Horizontal Flip

```python
# Augmentation does NOT include horizontal_flip
train_datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.10,
    # horizontal_flip=False  ← intentional: a mirrored "Keep Right" means "Keep Left"
)
```
**Domain knowledge matters:** flipping a traffic sign creates a semantically different (or invalid) sign.

---

## Top-K Accuracy Explained

In autonomous driving, even if the correct sign is ranked #2 or #3 by confidence, the system can still act correctly with a short candidate list.

```
Top-1 Accuracy: 97.35%  — exact match
Top-2 Accuracy: 98.64%  — correct sign in top 2 predictions
Top-3 Accuracy: 99.11%  — correct sign in top 3 predictions  ← most useful for ADAS
Top-5 Accuracy: 99.44%  — correct sign in top 5 predictions
```

---

## Confidence Distribution

```
Average confidence when CORRECT : ~0.97
Average confidence when WRONG   : ~0.60
```
The model is appropriately uncertain when it makes mistakes — lower confidence on wrong predictions enables reliable thresholding.

---

## Reusable Inference Function

```python
result = predict_sign("path/to/sign.jpg", model, top_k=5)
# Returns:
# {
#   'predicted_class': 14,
#   'predicted_label': 'Stop',
#   'confidence': 99.7,
#   'top_k': [
#     {'class': 14, 'label': 'Stop',    'prob': 99.7},
#     {'class': 17, 'label': 'No entry','prob': 0.2},
#     ...
#   ]
# }
```

---

## Technologies

`Python` · `TensorFlow 2.20` · `Keras 3.x` · `OpenCV 4.13` · `NumPy` · `Pandas` · `Matplotlib` · `Seaborn` · `scikit-learn`

---

## Saved Outputs

| File | Description |
|---|---|
| `PRAICP_1002_TrafficSignDetection.ipynb` | Full pipeline notebook |
| `traffic_sign_cnn.h5` | Trained model (17.1 MB) |
| `traffic_sign_cnn.keras` | Native Keras v3 format |
| `best_traffic_model.h5` | Best checkpoint by val_accuracy |
| `class_labels.json` | 43-class label map (GTSRB standard) |

---

## Future Improvements

| Enhancement | Expected Gain |
|---|---|
| Transfer Learning (ResNet50 / EfficientNet) | +10–20% on harder conditions |
| Larger input (64×64 or 96×96) | Better spatial feature resolution |
| Class weighting for rare signs | Improves accuracy on 200-image classes |
| Test-Time Augmentation (TTA) | More robust predictions at inference |
| Grad-CAM | Visualize which sign region the model focuses on |

---

*Project completed as part of the DataMites AI Capstone Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
