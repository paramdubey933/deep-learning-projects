# Vanilla GAN — MNIST Handwritten Digit Synthesis

A PyTorch implementation of a fully connected **Vanilla Generative Adversarial Network (GAN)** trained on the MNIST dataset to synthesize handwritten digits (`28×28` grayscale images) from `100`-dimensional Gaussian noise, complete with automated training diagnostics, publication-grade visualizations, and ReportLab PDF report generation.

Developed as **Assignment 4** for **Deep Learning (`CS40001`)** at the School of Computer Engineering, KIIT Deemed to be University.

---

## Key Highlights

- **Reproducible End-to-End Pipeline:** Deterministic seeding (`seed=42`) across NumPy, PyTorch, and cuDNN with a fixed `10,000`-image MNIST training subset.
- **Non-Saturating Adversarial Training:** Uses `BCEWithLogitsLoss`, `LeakyReLU(0.2)` activations, `Dropout(0.3)` in the Discriminator, `Tanh` output scaling (`[-1, 1]`), and momentum-damped Adam (`lr=0.0002`, `beta1=0.5`).
- **Automated Diagnostics & Figures:** Exports model checkpoints (`.pth`), per-epoch training metrics (`results/training_history.csv`), and 6 high-resolution (300 DPI) figures in `results/figures/`.
- **Automated PDF Reporting:** Includes two scripts that compile experimental metrics and figures into structured PDF reports (`Experimental_Result_Analysis.pdf` and `Project_Investigation_Report.pdf`).

---

## Model Architecture

The system comprises **2,019,857 trainable parameters** across two competing fully connected networks:

| Network | Layer Flow | Activations / Regularization | Parameters |
| :--- | :--- | :--- | :---: |
| **Generator (`G`)** | `100 → 256 → 512 → 1024 → 784` | `LeakyReLU(0.2)` on hidden layers, `Tanh` on output | `1,486,352` |
| **Discriminator (`D`)** | `784 → 512 → 256 → 1` | `LeakyReLU(0.2)` + `Dropout(0.3)` on hidden layers, raw logit output | `533,505` |

![Vanilla GAN Architecture Diagram](results/figures/architecture_diagram.png)

---

## Experimental Setup & Hyperparameters

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| **Dataset** | MNIST (`train=True`) | Reproducible `10,000`-image subset normalized to `[-1, 1]` |
| **Epochs** | `50` | `157` mini-batches/epoch (`7,850` total updates) |
| **Batch Size** | `64` | Mini-batch size for alternating `D` and `G` updates |
| **Latent Dimension (`z`)** | `100` | Sampled from standard normal distribution $\mathcal{N}(0, I)$ |
| **Optimizer** | Adam | Learning rate `0.0002`, `betas=(0.5, 0.999)` |
| **Loss Function** | `BCEWithLogitsLoss` | Non-saturating Generator loss $-\log D(G(z))$ |
| **Random Seed** | `42` | Controls data subsetting, initialization, and training order |

---

## Results & Visual Outputs

### Training Metrics Summary (`results/training_history.csv`)

| Milestone | Generator Loss ($L_G$) | Discriminator Loss ($L_D$) | $D_{\text{real}}$ Loss | $D_{\text{fake}}$ Loss | Mean $D(x)$ | Mean $D(G(z))$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1** | `0.7365` | `1.2919` | `0.4520` | `0.8399` | `0.646` | `0.564` |
| **Epoch 25** | `1.7630` | `0.9026` | `0.4723` | `0.4303` | `0.707` | `0.301` |
| **Epoch 50** | `1.1167` | `1.1447` | `0.5829` | `0.5618` | `0.608` | `0.394` |

### Final Generated Digits (`2 × 5` Grid)

![Final Generated Synthetic Digits](results/figures/final_synthetic_digits_2x5.png)

### Synthesis Progression (Epochs 1 → 50)

![Synthesis Progression Across Epochs](results/figures/synthesis_progression_grid.png)

### Training Loss & Discriminator Probability Curves

| Training Loss Trajectory | Discriminator Output Probabilities |
| :---: | :---: |
| ![Training Loss Curve](results/figures/training_loss_curve.png) | ![Discriminator Probabilities](results/figures/discriminator_probabilities.png) |

---

## Project Structure

```text
.
├── vanilla_gan_mnist.py                 # Main training, evaluation, and plotting script
├── generate_pdf_report.py               # Builds Experimental_Result_Analysis.pdf
├── generate_printed_project_report.py   # Builds Project_Investigation_Report.pdf
├── Experimental_Result_Analysis.pdf     # Concise 7-page experimental analysis PDF
├── Project_Investigation_Report.pdf     # Formal academic project investigation report PDF
├── assets/
│   └── kiit_logo.png                    # University crest used in the formal report
├── data/
│   └── MNIST/raw/                       # MNIST raw binary dataset files
└── results/
    ├── training_history.csv             # Per-epoch losses, probabilities, and timings
    ├── checkpoints/
    │   ├── vanilla_gan_generator.pth    # Trained Generator state dict
    │   └── vanilla_gan_discriminator.pth# Trained Discriminator state dict
    └── figures/
        ├── architecture_diagram.png
        ├── confidence_histogram.png
        ├── discriminator_probabilities.png
        ├── final_synthetic_digits_2x5.png
        ├── synthesis_progression_grid.png
        ├── training_loss_curve.png
        └── workflow_pipeline.png
```

---

## Getting Started

### Prerequisites

- Python `3.10+` (developed on Python `3.13.2`)
- Dependencies: `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `reportlab`

```bash
pip install torch torchvision numpy pandas matplotlib reportlab
```

> **Note:** `vanilla_gan_mnist.py` loads MNIST with `download=False` from `./data` by default. Ensure the MNIST raw files are present under `data/MNIST/raw/` before running.

### 1. Train the Vanilla GAN & Generate Figures

Run with the default assignment configuration (`50` epochs, batch size `64`, `10,000` samples, seed `42`):

```bash
python vanilla_gan_mnist.py
```

Optional CLI arguments:

```bash
python vanilla_gan_mnist.py \
  --epochs 50 \
  --batch-size 64 \
  --subset-size 10000 \
  --latent-dim 100 \
  --lr 0.0002 \
  --beta1 0.5 \
  --seed 42 \
  --data-dir ./data \
  --force-cpu
```

### 2. Compile the PDF Reports

After training finishes (or using the included `results/training_history.csv` and `results/figures/`):

```bash
python generate_pdf_report.py
python generate_printed_project_report.py
```

---

## Author & Course Information

- **Author:** Param Dubey (`Roll No: 23053339`, `Section: CSE17`)
- **Course:** Deep Learning (`CS40001`)
- **Faculty Mentor:** Dr. Partha Pratim Sarangi
- **Institution:** School of Computer Engineering, KIIT Deemed to be University
