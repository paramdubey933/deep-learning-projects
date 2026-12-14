# Comparative Analysis of Gradient Descent Optimizers for CNN-Based MNIST Digit Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20Training-ee4c2c)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Notebook-ff6f00)
![Dataset](https://img.shields.io/badge/Dataset-MNIST%20(70k%20Images)-4caf50)

A controlled empirical study comparing five gradient descent optimization algorithms—**SGD**, **SGD with Momentum**, **RMSprop**, **Adam**, and **Adagrad**—using an identical Convolutional Neural Network (CNN) architecture on the **MNIST** handwritten digit classification benchmark.

---

## Table of Contents

- [Overview & Experimental Setup](#overview--experimental-setup)
- [Dataset](#dataset)
- [CNN Architecture](#cnn-architecture)
- [Optimizers Benchmarked](#optimizers-benchmarked)
- [Experimental Results](#experimental-results)
- [Visualizations](#visualizations)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)

---

## Overview & Experimental Setup

To isolate the effect of the optimization algorithm on convergence speed, training stability, and generalization, every run uses the **exact same CNN architecture, weight initialization seed, preprocessing pipeline, and training hyperparameters**:

| Parameter | Value |
|---|---|
| **Dataset** | MNIST (`28 × 28 × 1` grayscale, 10 classes) |
| **Train / Validation / Test Split** | `54,000` / `6,000` (10% val split) / `10,000` |
| **Learning Rate** | `0.001` (all optimizers) |
| **Batch Size** | `64` |
| **Epochs** | `15` |
| **Loss Function** | Cross-Entropy Loss (`nn.CrossEntropyLoss` / `categorical_crossentropy`) |
| **Random Seed** | `42` |

---

## Dataset

The [MNIST](http://yann.lecun.com/exdb/mnist/) dataset consists of `70,000` grayscale images (`28 × 28` pixels) of handwritten digits `0–9` (`60,000` training + `10,000` test).

**Preprocessing:**
- Pixel intensities are scaled from `[0, 255]` to `[0.0, 1.0]`.
- Inputs are shaped as `(N, 1, 28, 28)` in PyTorch (or `(N, 28, 28, 1)` in TensorFlow/Keras).
- Training data is split 90/10 into `54,000` training samples and `6,000` validation samples.

![Sample MNIST Images](sample_mnist_images.png)

---

## CNN Architecture

All five experiments evaluate the same 3-block Convolutional Neural Network (`MNIST_CNN`):

| Layer | Configuration | Output Shape |
|---|---|---|
| **Input** | Grayscale digit image | `28 × 28 × 1` |
| **Conv2D (Block 1)** | 32 filters, `3 × 3`, `padding=1` (`same`), ReLU | `28 × 28 × 32` |
| **BatchNorm2d** | Channel-wise normalization (`32`) | `28 × 28 × 32` |
| **MaxPool2d** | `2 × 2` pooling | `14 × 14 × 32` |
| **Conv2D (Block 2)** | 64 filters, `3 × 3`, `padding=1` (`same`), ReLU | `14 × 14 × 64` |
| **BatchNorm2d** | Channel-wise normalization (`64`) | `14 × 14 × 64` |
| **MaxPool2d** | `2 × 2` pooling | `7 × 7 × 64` |
| **Conv2D (Block 3)** | 128 filters, `3 × 3`, `padding=1` (`same`), ReLU | `7 × 7 × 128` |
| **MaxPool2d** | `2 × 2` pooling | `3 × 3 × 128` |
| **Flatten** | Flatten feature maps | `1152` |
| **Linear (Dense)** | 128 units, ReLU | `128` |
| **Dropout** | `p = 0.5` | `128` |
| **Output Linear** | 10 units (logits / Softmax) | `10` |

---

## Optimizers Benchmarked

| Optimizer | Configuration | Mechanism |
|---|---|---|
| **SGD** | `lr = 0.001` | Standard mini-batch stochastic gradient updates |
| **SGD + Momentum** | `lr = 0.001, momentum = 0.9` | Accumulates velocity vector to accelerate through consistent gradient directions |
| **RMSprop** | `lr = 0.001` | Scales step size per parameter using an exponential moving average of squared gradients |
| **Adam** | `lr = 0.001` | Combines first-moment momentum and second-moment adaptive scaling with bias correction |
| **Adagrad** | `lr = 0.001` | Scales learning rate inversely by the cumulative sum of all past squared gradients |

---

## Experimental Results

Results recorded in [`experiment_results.json`](experiment_results.json) from the PyTorch evaluation on the `10,000`-image MNIST test set:

| Optimizer | Test Loss | Test Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Wall-Clock Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **Adam** *(Best)* | `0.0344` | **99.38%** | **99.38%** | **99.38%** | **99.38%** | `1591.3` |
| **SGD + Momentum** | **0.0211** | `99.34%` | `99.34%` | `99.34%` | `99.34%` | `926.8` |
| **RMSprop** | `0.0498` | `99.17%` | `99.17%` | `99.17%` | `99.17%` | `18773.2` |
| **Adagrad** | `0.0337` | `98.89%` | `98.89%` | `98.89%` | `98.89%` | `938.2` |
| **SGD** | `0.0522` | `98.42%` | `98.42%` | `98.42%` | `98.42%` | `8580.2` |

> **Note on Training Times:** `training_time` measures wall-clock duration via `time.time()` during CPU execution. Larger durations for `RMSprop` and `SGD` reflect host system throttling/sleep during the run rather than algorithmic per-step complexity.

---

## Visualizations

The training scripts generate 9 diagnostic plots (`plot_A` through `plot_I`) covering training dynamics, aggregate metrics, and class-level error analysis.

### Learning Curves (Plots A–D)

| Training Accuracy | Validation Accuracy |
|---|---|
| ![Training Accuracy](plot_A_train_accuracy.png) | ![Validation Accuracy](plot_B_val_accuracy.png) |

| Training Loss | Validation Loss |
|---|---|
| ![Training Loss](plot_C_train_loss.png) | ![Validation Loss](plot_D_val_loss.png) |

### Aggregate Performance & Runtime (Plots E–G)

| Final Test Accuracy | Training Time |
|---|---|
| ![Test Accuracy](plot_E_test_accuracy.png) | ![Training Time](plot_F_training_time.png) |

![Precision Recall F1](plot_G_prec_rec_f1.png)

### Best Optimizer Error Analysis — Adam (Plots H–I)

| Confusion Matrix (10×10) | Per-Class Accuracy |
|---|---|
| ![Confusion Matrix](plot_H_confusion_matrix.png) | ![Per-Class Accuracy](plot_I_per_class_accuracy.png) |

---

## Key Findings

1. **Adam Achieved Highest Test Accuracy (`99.38%`):** Combining adaptive learning rates with momentum enabled rapid convergence in early epochs and strong overall generalization.
2. **SGD + Momentum Closed the Gap (`99.34%`, Lowest Test Loss `0.0211`):** Adding `momentum = 0.9` dramatically improved over vanilla SGD (`98.42%`), delivering near-Adam accuracy with minimal optimizer state overhead.
3. **RMSprop Converged Quickly (`99.17%`):** Reached high validation accuracy within the first few epochs, though validation loss showed slight upward drift in later epochs compared to SGD + Momentum.
4. **Adagrad Plateaued Early (`98.89%`):** Monotonic accumulation of squared gradients continuously shrinks the effective learning rate, limiting late-epoch fine-tuning on dense image data.
5. **Vanilla SGD Trailed (`98.42%`):** With a small fixed learning rate (`0.001`) and no momentum, 15 epochs were insufficient for SGD to match accelerated or adaptive methods.
6. **Class-Level Accuracy (`Adam`):** Every digit class exceeded `98.4%` accuracy (`0` highest at `99.9%`, `9` lowest at `98.4%`), with remaining errors concentrated among visually similar pairs such as `9 ↔ 4`, `3 ↔ 5`, and `9 ↔ 5`.

---

## Project Structure

```text
cnn-based-mnist-image-classification/
├── train_and_generate_plots.py            # PyTorch training & evaluation pipeline (GPU/CPU via DataLoader)
├── train_fast.py                          # CPU-optimized PyTorch pipeline using pre-loaded TensorDataset
├── Param_Dubey_23053339_DL_Assignment.ipynb # Interactive TensorFlow/Keras notebook implementation
├── build_notebook.py                      # Script to programmatically generate the Jupyter notebook
├── build_report.py                        # Script to build the .docx academic report (template)
├── build_report_with_images.py            # Script to build the .docx report embedding plots & JSON metrics
├── DL_Mini_Project_Report_Param.pdf       # Compiled project report PDF
├── experiment_results.json                # Saved test metrics and best optimizer summary
├── data/
│   └── MNIST/raw/                         # MNIST IDX image & label archives
├── sample_mnist_images.png                # Sample grid (2 images per digit class 0–9)
└── plot_A_*.png ... plot_I_*.png          # Generated training, evaluation, and error-analysis figures
```

---

## Getting Started

### Prerequisites

- Python `3.9+`
- Core packages for the PyTorch scripts:
  ```bash
  pip install torch torchvision numpy matplotlib seaborn scikit-learn
  ```
- Additional packages if running the Keras notebook or report builders:
  ```bash
  pip install tensorflow jupyter python-docx
  ```

### Run the PyTorch Experiment & Regenerate Plots

For fast CPU execution with pre-loaded tensors:
```bash
python train_fast.py
```

Or run the standard `DataLoader` pipeline (automatically uses CUDA if available):
```bash
python train_and_generate_plots.py
```

Both scripts download MNIST to `./data` (if not already present), train all 5 optimizers for 15 epochs, print a summary table, save `experiment_results.json`, and regenerate `sample_mnist_images.png` along with `plot_A`–`plot_I`.

### Run the TensorFlow/Keras Notebook

```bash
jupyter notebook Param_Dubey_23053339_DL_Assignment.ipynb
```

### Generate the `.docx` Report

Ensure `experiment_results.json` and all plot `.png` files are present in the working directory, then check/adjust the output path in `build_report_with_images.py` and run:
```bash
python build_report_with_images.py
```
