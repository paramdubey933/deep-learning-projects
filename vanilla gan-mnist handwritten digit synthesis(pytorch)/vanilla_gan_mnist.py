"""
Vanilla Generative Adversarial Network (GAN) on MNIST Handwritten Digits
Deep Learning Assignment - 4
KIIT Deemed to be University | School of Computer Applications

Author: DL Student (Seed: 42)
Framework: PyTorch 2.13
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seed(seed=42):
    """Ensure complete reproducibility across runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Generator(nn.Module):
    """
    Vanilla GAN Generator:
    Maps 100-dimensional standard normal noise vector z ~ N(0, 1)
    to a 784-dimensional flattened grayscale image (28x28) with tanh activation [-1, 1].
    """
    def __init__(self, latent_dim=100, hidden_dims=[256, 512, 1024], output_dim=784):
        super(Generator, self).__init__()
        layers = []
        in_dim = latent_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))
        layers.append(nn.Tanh())
        self.network = nn.Sequential(*layers)

    def forward(self, z):
        return self.network(z)


class Discriminator(nn.Module):
    """
    Vanilla GAN Discriminator:
    Maps a 784-dimensional image vector to a single scalar logit
    indicating whether the input image is real (MNIST) or synthetic (Generator).
    """
    def __init__(self, input_dim=784, hidden_dims=[512, 256], dropout_rate=0.3):
        super(Discriminator, self).__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))  # Outputs raw logit
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def get_mnist_subset_dataloader(data_dir='./data', subset_size=10000, batch_size=64, seed=42):
    """
    Loads MNIST training dataset, normalizes pixel intensities to [-1, 1],
    and extracts a reproducible subset of exactly 10,000 images.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Scale [0, 1] to [-1, 1]
    ])

    full_trainset = datasets.MNIST(root=data_dir, train=True, download=False, transform=transform)
    
    # Reproducible subset indices
    rng = np.random.RandomState(seed)
    subset_indices = rng.choice(len(full_trainset), size=subset_size, replace=False)
    
    train_subset = Subset(full_trainset, subset_indices)
    dataloader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, drop_last=False)
    
    return dataloader, subset_indices


def train_vanilla_gan(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.force_cpu else 'cpu')
    print(f"[*] Executing on device: {device} | Reproducibility Seed: {args.seed}")

    os.makedirs('results/checkpoints', exist_ok=True)
    os.makedirs('results/figures', exist_ok=True)

    # 1. Load Data
    dataloader, subset_indices = get_mnist_subset_dataloader(
        data_dir=args.data_dir,
        subset_size=args.subset_size,
        batch_size=args.batch_size,
        seed=args.seed
    )
    num_batches = len(dataloader)
    print(f"[*] Training Subset: {args.subset_size} samples across {num_batches} batches/epoch.")

    # 2. Initialize Models
    latent_dim = args.latent_dim
    generator = Generator(latent_dim=latent_dim).to(device)
    discriminator = Discriminator().to(device)

    # 3. Optimizers & Loss Function
    criterion = nn.BCEWithLogitsLoss()
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    # Fixed noise vectors for monitoring progression across training
    # Exactly 10 fixed noise vectors sampled from standard normal distribution
    fixed_noise_10 = torch.randn(10, latent_dim, device=device)

    # Training metrics history
    history = {
        'epoch': [],
        'generator_loss': [],
        'discriminator_loss': [],
        'd_loss_real': [],
        'd_loss_fake': [],
        'd_real_prob': [],
        'd_fake_prob': [],
        'epoch_duration_sec': []
    }

    progression_images = {}  # Store generated images at milestone epochs

    print("[*] Starting Vanilla GAN Alternate Training (50 Epochs)...")
    start_total_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        g_losses, d_losses = [], []
        d_real_losses, d_fake_losses = [], []
        d_real_probs, d_fake_probs = [], []

        for i, (real_imgs, _) in enumerate(dataloader):
            current_batch_size = real_imgs.size(0)
            real_imgs = real_imgs.view(current_batch_size, -1).to(device)

            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # -----------------------------------------------------------
            # (1) Update Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            #     equivalently minimize BCEWithLogitsLoss
            # -----------------------------------------------------------
            optimizer_D.zero_grad()

            # Real images loss
            d_real_logits = discriminator(real_imgs)
            loss_D_real = criterion(d_real_logits, real_labels)

            # Generated (fake) images loss
            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_imgs = generator(z)
            d_fake_logits = discriminator(fake_imgs.detach())
            loss_D_fake = criterion(d_fake_logits, fake_labels)

            # Total Discriminator loss
            loss_D = loss_D_real + loss_D_fake
            loss_D.backward()
            optimizer_D.step()

            # -----------------------------------------------------------
            # (2) Update Generator: maximize log(D(G(z)))
            #     equivalently minimize BCEWithLogitsLoss against real labels
            # -----------------------------------------------------------
            optimizer_G.zero_grad()

            d_fake_logits_for_G = discriminator(fake_imgs)
            loss_G = criterion(d_fake_logits_for_G, real_labels)

            loss_G.backward()
            optimizer_G.step()

            # Track metrics
            g_losses.append(loss_G.item())
            d_losses.append(loss_D.item())
            d_real_losses.append(loss_D_real.item())
            d_fake_losses.append(loss_D_fake.item())
            d_real_probs.append(torch.sigmoid(d_real_logits).mean().item())
            d_fake_probs.append(torch.sigmoid(d_fake_logits).mean().item())

        epoch_duration = time.time() - epoch_start
        mean_g_loss = float(np.mean(g_losses))
        mean_d_loss = float(np.mean(d_losses))
        mean_d_real = float(np.mean(d_real_losses))
        mean_d_fake = float(np.mean(d_fake_losses))
        mean_prob_real = float(np.mean(d_real_probs))
        mean_prob_fake = float(np.mean(d_fake_probs))

        history['epoch'].append(epoch)
        history['generator_loss'].append(mean_g_loss)
        history['discriminator_loss'].append(mean_d_loss)
        history['d_loss_real'].append(mean_d_real)
        history['d_loss_fake'].append(mean_d_fake)
        history['d_real_prob'].append(mean_prob_real)
        history['d_fake_prob'].append(mean_prob_fake)
        history['epoch_duration_sec'].append(epoch_duration)

        # Milestone image generation
        if epoch in [1, 5, 10, 20, 25, 30, 40, 50]:
            with torch.no_grad():
                generator.eval()
                sample_imgs = generator(fixed_noise_10).view(-1, 28, 28).cpu().numpy()
                progression_images[epoch] = sample_imgs
                generator.train()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
                  f"D Loss: {mean_d_loss:.4f} (Real: {mean_d_real:.4f}, Fake: {mean_d_fake:.4f}) | "
                  f"G Loss: {mean_g_loss:.4f} | "
                  f"D(x): {mean_prob_real:.3f} | D(G(z)): {mean_prob_fake:.3f} | "
                  f"Time: {epoch_duration:.2f}s")

    total_training_time = time.time() - start_total_time
    print(f"[*] Training finished in {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes).")

    # Save model checkpoints
    torch.save(generator.state_dict(), 'results/checkpoints/vanilla_gan_generator.pth')
    torch.save(discriminator.state_dict(), 'results/checkpoints/vanilla_gan_discriminator.pth')
    print("[*] Saved model checkpoints to results/checkpoints/")

    # Save training history dataframe
    df_history = pd.DataFrame(history)
    df_history.to_csv('results/training_history.csv', index=False)
    print("[*] Saved training history to results/training_history.csv")

    # Generate final deliverable: Exactly 10 newly generated synthetic digit images in a 2x5 grid
    generate_and_save_deliverables(generator, discriminator, history, progression_images, device, args)


def generate_and_save_deliverables(generator, discriminator, history, progression_images, device, args):
    """
    Generates all official plots, figures, and deliverables:
    1. Deliverable 1: Exactly 10 synthetic digits in a 2x5 grid
    2. Deliverable 2: Generator and Discriminator loss plot vs. epochs
    3. Additional Publication Figures:
       - Discriminator Probabilities D(x) and D(G(z)) vs. epochs
       - Synthesis Progression Grid across epochs (Epoch 1, 10, 25, 40, 50)
       - Discriminator Confidence Distribution Histogram
       - Architectural Topology Diagram
    """
    generator.eval()
    discriminator.eval()

    # -------------------------------------------------------------------------
    # 1. Official Deliverable: Exactly 10 Newly Generated Images in a 2 x 5 Grid
    # -------------------------------------------------------------------------
    # Sample 10 brand-new random noise vectors z ~ N(0, 1) with fixed evaluation seed
    eval_rng = torch.Generator(device=device).manual_seed(999)
    final_noise_10 = torch.randn(10, args.latent_dim, generator=eval_rng, device=device)
    with torch.no_grad():
        final_gen_imgs = generator(final_noise_10).view(-1, 28, 28).cpu().numpy()
        # Rescale from [-1, 1] to [0, 1] for visualization
        final_gen_imgs = (final_gen_imgs + 1.0) / 2.0

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    plt.subplots_adjust(wspace=0.2, hspace=0.35, top=0.88, bottom=0.08)

    for idx, ax in enumerate(axes.flat):
        ax.imshow(final_gen_imgs[idx], cmap='gray', interpolation='nearest')
        ax.set_title(f"Sample #{idx+1}", fontsize=11, fontweight='bold', pad=4)
        ax.axis('off')

    plt.suptitle("Generated MNIST Synthetic Digits (Vanilla GAN: 50 Epochs, 2 × 5 Grid)",
                 fontsize=14, fontweight='bold', y=0.97)
    deliverable_grid_path = 'results/figures/final_synthetic_digits_2x5.png'
    plt.savefig(deliverable_grid_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[*] Generated deliverable: {deliverable_grid_path}")

    # -------------------------------------------------------------------------
    # 2. Official Deliverable: Generator and Discriminator Loss vs Epochs
    # -------------------------------------------------------------------------
    epochs = history['epoch']
    g_loss = history['generator_loss']
    d_loss = history['discriminator_loss']

    plt.figure(figsize=(9, 5.2), dpi=300)
    plt.plot(epochs, g_loss, label='Generator Loss (L_G = -log D(G(z)))', color='#1f77b4', lw=2.2)
    plt.plot(epochs, d_loss, label='Discriminator Loss (L_D)', color='#d62728', lw=2.2)
    
    # Milestone annotations
    plt.axvline(x=1, color='#7f7f7f', linestyle='--', alpha=0.6)
    plt.text(1.5, max(g_loss)*0.85, 'Early Training\n(Epoch 1)', fontsize=9, color='#333333', style='italic')
    
    plt.axvline(x=25, color='#7f7f7f', linestyle='--', alpha=0.6)
    plt.text(25.5, max(g_loss)*0.85, 'Middle Training\n(Epoch 25)', fontsize=9, color='#333333', style='italic')

    plt.axvline(x=50, color='#7f7f7f', linestyle='--', alpha=0.6)
    plt.text(42.5, max(g_loss)*0.85, 'Final Epoch\n(Epoch 50)', fontsize=9, color='#333333', style='italic')

    plt.title('Vanilla GAN Training Loss Trajectory (MNIST, 50 Epochs, Batch Size = 64)',
              fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Epoch', fontsize=11, fontweight='bold')
    plt.ylabel('Binary Cross-Entropy Loss', fontsize=11, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='#f8f9fa', edgecolor='#cccccc', fontsize=10, loc='upper right')
    plt.tight_layout()

    loss_curve_path = 'results/figures/training_loss_curve.png'
    plt.savefig(loss_curve_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[*] Generated deliverable: {loss_curve_path}")

    # -------------------------------------------------------------------------
    # 3. Figure: Discriminator Probabilities D(x) and D(G(z)) vs Epochs
    # -------------------------------------------------------------------------
    plt.figure(figsize=(9, 4.8), dpi=300)
    plt.plot(epochs, history['d_real_prob'], label='Real Images: D(x) Probability', color='#2ca02c', lw=2.0)
    plt.plot(epochs, history['d_fake_prob'], label='Synthetic Images: D(G(z)) Probability', color='#ff7f0e', lw=2.0)
    plt.axhline(y=0.5, color='#333333', linestyle=':', lw=1.5, label='Theoretical Nash Equilibrium (0.5)')
    
    plt.title('Discriminator Output Probabilities D(x) vs. D(G(z)) Across 50 Epochs',
              fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Epoch', fontsize=11, fontweight='bold')
    plt.ylabel('Sigmoidal Output Probability', fontsize=11, fontweight='bold')
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='#f8f9fa', edgecolor='#cccccc', fontsize=10, loc='center right')
    plt.tight_layout()

    prob_curve_path = 'results/figures/discriminator_probabilities.png'
    plt.savefig(prob_curve_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[*] Generated deliverable: {prob_curve_path}")

    # -------------------------------------------------------------------------
    # 4. Figure: Visual Synthesis Progression Across Epochs (1, 10, 25, 40, 50)
    # -------------------------------------------------------------------------
    milestones = [1, 10, 25, 40, 50]
    fig, axes = plt.subplots(len(milestones), 10, figsize=(12, 6.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    plt.subplots_adjust(wspace=0.1, hspace=0.3, top=0.90, bottom=0.05, left=0.12, right=0.98)

    for row_idx, ep in enumerate(milestones):
        imgs = progression_images[ep]
        imgs_rescaled = (imgs + 1.0) / 2.0
        for col_idx in range(10):
            ax = axes[row_idx, col_idx]
            ax.imshow(imgs_rescaled[col_idx], cmap='gray', interpolation='nearest')
            ax.axis('off')
            if row_idx == 0:
                ax.set_title(f"Sample {col_idx+1}", fontsize=8, pad=2)

        # Label for the row
        axes[row_idx, 0].text(-0.4, 0.5, f"Epoch {ep:02d}", transform=axes[row_idx, 0].transAxes,
                              fontsize=10, fontweight='bold', va='center', ha='right', color='#1a365d')

    plt.suptitle("Qualitative Progression of Synthetic Handwritten Digits Across Training (Epochs 1 → 50)",
                 fontsize=13, fontweight='bold', y=0.96)
    progression_path = 'results/figures/synthesis_progression_grid.png'
    plt.savefig(progression_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[*] Generated deliverable: {progression_path}")

    # -------------------------------------------------------------------------
    # 5. Figure: Discriminator Confidence Distribution (Early vs Final Epoch)
    # -------------------------------------------------------------------------
    # Sample 1000 real images and 1000 generated images to plot probability histograms
    with torch.no_grad():
        test_z = torch.randn(1000, args.latent_dim, device=device)
        test_fake = generator(test_z)
        pred_fake_probs = torch.sigmoid(discriminator(test_fake)).cpu().numpy().flatten()

    # Load 1000 real images
    dataloader_test, _ = get_mnist_subset_dataloader(
        data_dir=args.data_dir, subset_size=1000, batch_size=1000, seed=123
    )
    for real_batch, _ in dataloader_test:
        with torch.no_grad():
            real_batch = real_batch.view(real_batch.size(0), -1).to(device)
            pred_real_probs = torch.sigmoid(discriminator(real_batch)).cpu().numpy().flatten()
        break

    plt.figure(figsize=(9, 4.5), dpi=300)
    plt.hist(pred_real_probs, bins=40, alpha=0.65, color='#2ca02c', label='Real MNIST Images D(x)', density=True)
    plt.hist(pred_fake_probs, bins=40, alpha=0.65, color='#ff7f0e', label='Synthetic Digits D(G(z))', density=True)
    plt.axvline(x=0.5, color='#333333', linestyle='--', lw=1.5, label='Decision Boundary (0.5)')

    plt.title('Discriminator Output Probability Distribution at Final Epoch 50',
              fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Sigmoidal Output Probability', fontsize=11, fontweight='bold')
    plt.ylabel('Density', fontsize=11, fontweight='bold')
    plt.xlim(0.0, 1.0)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(frameon=True, facecolor='#f8f9fa', edgecolor='#cccccc', fontsize=10)
    plt.tight_layout()

    conf_hist_path = 'results/figures/confidence_histogram.png'
    plt.savefig(conf_hist_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[*] Generated deliverable: {conf_hist_path}")

    # -------------------------------------------------------------------------
    # 6. Figure: Architecture Topology Diagram
    # -------------------------------------------------------------------------
    create_architecture_diagram('results/figures/architecture_diagram.png')
    print("[*] Generated deliverable: results/figures/architecture_diagram.png")


def create_architecture_diagram(output_path):
    """
    Renders a clean, publication-ready architectural topology diagram of
    the Vanilla GAN Generator and Discriminator networks.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    # Generator diagram
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6)
    ax1.axis('off')
    ax1.set_title("Generator Network (G: Noise → Synthetic Image)", fontsize=12, fontweight='bold', pad=10, color='#1e3d59')

    g_blocks = [
        ("Input Noise z\nz ~ N(0, 1)\nDim: 100", 0.5, 2.0, 1.4, 2.0, '#e3f2fd', '#1976d2'),
        ("Linear + LeakyReLU\n256 Units\nα = 0.2", 2.4, 1.8, 1.4, 2.4, '#e8f5e9', '#388e3c'),
        ("Linear + LeakyReLU\n512 Units\nα = 0.2", 4.3, 1.5, 1.4, 3.0, '#fff3e0', '#f57c00'),
        ("Linear + LeakyReLU\n1024 Units\nα = 0.2", 6.2, 1.2, 1.4, 3.6, '#f3e5f5', '#7b1fa2'),
        ("Linear + Tanh\n784 Units\n28 × 28 image", 8.1, 1.7, 1.4, 2.6, '#e0f7fa', '#0097a7')
    ]

    import matplotlib.patches as mpatches

    for label, x, y, w, h, bg, border in g_blocks:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", facecolor=bg, edgecolor=border, lw=1.8)
        ax1.add_patch(rect)
        ax1.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=8, fontweight='semibold', color='#212121')

    # Add arrows for G
    for x in [1.9, 3.8, 5.7, 7.6]:
        ax1.annotate('', xy=(x + 0.5, 3.0), xytext=(x, 3.0),
                     arrowprops=dict(facecolor='#424242', edgecolor='#424242', width=1.5, headwidth=6))

    # Discriminator diagram
    ax2.set_xlim(0, 8.5)
    ax2.set_ylim(0, 6)
    ax2.axis('off')
    ax2.set_title("Discriminator Network (D: Image → Validity Logit)", fontsize=12, fontweight='bold', pad=10, color='#1e3d59')

    d_blocks = [
        ("Input Image x\nReal or Fake\nDim: 784", 0.5, 1.5, 1.5, 3.0, '#e0f7fa', '#0097a7'),
        ("Linear + LeakyReLU\n512 Units (Drop 0.3)\nα = 0.2", 2.5, 1.8, 1.5, 2.4, '#fff3e0', '#f57c00'),
        ("Linear + LeakyReLU\n256 Units (Drop 0.3)\nα = 0.2", 4.5, 2.0, 1.5, 2.0, '#e8f5e9', '#388e3c'),
        ("Linear Layer\n1 Logit Output\n(P(Real) via Sigmoid)", 6.5, 2.3, 1.5, 1.4, '#ffebee', '#d32f2f')
    ]

    for label, x, y, w, h, bg, border in d_blocks:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", facecolor=bg, edgecolor=border, lw=1.8)
        ax2.add_patch(rect)
        ax2.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=8, fontweight='semibold', color='#212121')

    # Add arrows for D
    for x in [2.0, 4.0, 6.0]:
        ax2.annotate('', xy=(x + 0.5, 3.0), xytext=(x, 3.0),
                     arrowprops=dict(facecolor='#424242', edgecolor='#424242', width=1.5, headwidth=6))

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Vanilla GAN on MNIST Handwritten Digits")
    parser.add_argument('--epochs', type=int, default=50, help='Total training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=64, help='Mini-batch size (default: 64)')
    parser.add_argument('--subset-size', type=int, default=10000, help='Training image subset size (default: 10000)')
    parser.add_argument('--latent-dim', type=int, default=100, help='Dimensionality of noise vector z (default: 100)')
    parser.add_argument('--lr', type=float, default=0.0002, help='Adam learning rate (default: 0.0002)')
    parser.add_argument('--beta1', type=float, default=0.5, help='Adam beta1 parameter (default: 0.5)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--data-dir', type=str, default='./data', help='Path to dataset directory')
    parser.add_argument('--force-cpu', action='store_true', help='Force CPU execution')

    args = parser.parse_args()
    train_vanilla_gan(args)
