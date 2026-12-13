"""
Train CNN on MNIST with 5 Gradient Descent Optimizers in PyTorch
and generate all 9 required plots (Plot A to I) and exact metrics table.
"""

import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── 1. Load MNIST Dataset ──────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(), # scales to [0.0, 1.0]
])

full_train_dataset = torchvision.datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root="./data", train=False, download=True, transform=transform
)

# 10% validation split (54,000 train, 6,000 val)
train_size = 54000
val_size = 6000
train_dataset, val_dataset = random_split(
    full_train_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

BATCH_SIZE = 64
EPOCHS = 15

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples  : {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples      : {len(test_dataset)}")

# Save sample MNIST images plot (Figure 1)
fig, axes = plt.subplots(2, 10, figsize=(18, 4))
fig.suptitle("Sample MNIST Images — Two Examples Per Digit Class (0–9)", fontsize=13, fontweight="bold")
raw_data = torchvision.datasets.MNIST(root="./data", train=True, download=True)
images_per_class = {i: [] for i in range(10)}
for img, label in raw_data:
    if len(images_per_class[label]) < 2:
        images_per_class[label].append(img)
    if all(len(v) == 2 for v in images_per_class.values()):
        break

for digit in range(10):
    for row in range(2):
        axes[row, digit].imshow(images_per_class[digit][row], cmap="gray")
        if row == 0:
            axes[row, digit].set_title(f"Digit {digit}", fontsize=9, fontweight="bold")
        axes[row, digit].axis("off")

plt.tight_layout()
plt.savefig("sample_mnist_images.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: sample_mnist_images.png")


# ── 2. CNN Architecture Definition ──────────────────────────────────────────
class MNIST_CNN(nn.Module):
    """
    CNN Architecture matching assignment specifications:
    - Input: 28x28x1
    - Conv2D (32 filters, 3x3, ReLU, padding=same) -> BatchNorm -> MaxPool2D(2x2) -> 14x14x32
    - Conv2D (64 filters, 3x3, ReLU, padding=same) -> BatchNorm -> MaxPool2D(2x2) -> 7x7x64
    - Conv2D (128 filters, 3x3, ReLU, padding=same) -> MaxPool2D(2x2) -> 3x3x128
    - Flatten (1152) -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(10, Softmax)
    """
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Dense layers
        self.fc1 = nn.Linear(128 * 3 * 3, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x):
        # Block 1
        x = self.pool1(self.bn1(F.relu(self.conv1(x))))
        # Block 2
        x = self.pool2(self.bn2(F.relu(self.conv2(x))))
        # Block 3
        x = self.pool3(F.relu(self.conv3(x)))
        # Flatten
        x = x.view(x.size(0), -1)
        # Classifier
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x) # Logits (CrossEntropyLoss applies Softmax internally)
        return x


# ── 3. Optimizers & Training Function ───────────────────────────────────────
def get_optimizer(name, model):
    lr = 0.001
    if name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=lr)
    elif name == "SGD+Momentum":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif name == "RMSprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr)
    elif name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif name == "Adagrad":
        return torch.optim.Adagrad(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {name}")

optimizer_names = ["SGD", "SGD+Momentum", "RMSprop", "Adam", "Adagrad"]
histories = {}
training_times = {}
test_results = {}

criterion = nn.CrossEntropyLoss()

for opt_name in optimizer_names:
    print("\n" + "="*60)
    print(f"  Training with Optimizer: {opt_name}")
    print("="*60)
    
    # Fresh model initialization
    torch.manual_seed(42)
    model = MNIST_CNN().to(device)
    optimizer = get_optimizer(opt_name, model)
    
    train_acc_history = []
    val_acc_history = []
    train_loss_history = []
    val_loss_history = []
    
    t_start = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        # ── Training phase ──
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        # ── Validation phase ──
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val
        
        train_acc_history.append(epoch_train_acc)
        val_acc_history.append(epoch_val_acc)
        train_loss_history.append(epoch_train_loss)
        val_loss_history.append(epoch_val_loss)
        
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Acc: {epoch_train_acc*100:.2f}% | Train Loss: {epoch_train_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}% | Val Loss: {epoch_val_loss:.4f}")
        
    t_end = time.time()
    elapsed_time = t_end - t_start
    training_times[opt_name] = elapsed_time
    histories[opt_name] = {
        "accuracy": train_acc_history,
        "val_accuracy": val_acc_history,
        "loss": train_loss_history,
        "val_loss": val_loss_history,
    }
    
    # ── Evaluation on Test Set ──
    model.eval()
    test_running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_running_loss += loss.item() * images.size(0)
            
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    test_loss = test_running_loss / len(test_dataset)
    test_acc = np.mean(all_preds == all_targets)
    precision = precision_score(all_targets, all_preds, average="weighted", zero_division=0)
    recall = recall_score(all_targets, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    conf_mat = confusion_matrix(all_targets, all_preds)
    
    test_results[opt_name] = {
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "conf_mat": conf_mat.tolist(),
        "y_pred": all_preds,
        "y_true": all_targets,
    }
    print(f"\n[OK] Finished '{opt_name}' | Test Acc: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f} | Training Time: {elapsed_time:.1f}s")


# ── 4. Generate All Required Plots ──────────────────────────────────────────
epochs_axis = list(range(1, EPOCHS + 1))
COLORS = {
    "SGD": "#e63946",
    "SGD+Momentum": "#f4a261",
    "RMSprop": "#2a9d8f",
    "Adam": "#457b9d",
    "Adagrad": "#6a4c93",
}
LINESTYLES = {
    "SGD": "-",
    "SGD+Momentum": "--",
    "RMSprop": "-.",
    "Adam": ":",
    "Adagrad": (0, (3, 1, 1, 1)),
}

# Plot A: Training Accuracy vs. Epoch
fig, ax = plt.subplots(figsize=(10, 5))
for opt_name in optimizer_names:
    ax.plot(epochs_axis, histories[opt_name]["accuracy"], label=opt_name,
            color=COLORS[opt_name], linestyle=LINESTYLES[opt_name], linewidth=2.2)
ax.set_title("(A) Training Accuracy vs. Epoch", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Training Accuracy", fontsize=11)
ax.legend(title="Optimizer", fontsize=9.5)
ax.grid(alpha=0.3)
ax.set_xticks(epochs_axis)
plt.tight_layout()
plt.savefig("plot_A_train_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot B: Validation Accuracy vs. Epoch
fig, ax = plt.subplots(figsize=(10, 5))
for opt_name in optimizer_names:
    ax.plot(epochs_axis, histories[opt_name]["val_accuracy"], label=opt_name,
            color=COLORS[opt_name], linestyle=LINESTYLES[opt_name], linewidth=2.2)
ax.set_title("(B) Validation Accuracy vs. Epoch", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Validation Accuracy", fontsize=11)
ax.legend(title="Optimizer", fontsize=9.5)
ax.grid(alpha=0.3)
ax.set_xticks(epochs_axis)
plt.tight_layout()
plt.savefig("plot_B_val_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot C: Training Loss vs. Epoch
fig, ax = plt.subplots(figsize=(10, 5))
for opt_name in optimizer_names:
    ax.plot(epochs_axis, histories[opt_name]["loss"], label=opt_name,
            color=COLORS[opt_name], linestyle=LINESTYLES[opt_name], linewidth=2.2)
ax.set_title("(C) Training Loss vs. Epoch", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Training Loss", fontsize=11)
ax.legend(title="Optimizer", fontsize=9.5)
ax.grid(alpha=0.3)
ax.set_xticks(epochs_axis)
plt.tight_layout()
plt.savefig("plot_C_train_loss.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot D: Validation Loss vs. Epoch
fig, ax = plt.subplots(figsize=(10, 5))
for opt_name in optimizer_names:
    ax.plot(epochs_axis, histories[opt_name]["val_loss"], label=opt_name,
            color=COLORS[opt_name], linestyle=LINESTYLES[opt_name], linewidth=2.2)
ax.set_title("(D) Validation Loss vs. Epoch", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Validation Loss", fontsize=11)
ax.legend(title="Optimizer", fontsize=9.5)
ax.grid(alpha=0.3)
ax.set_xticks(epochs_axis)
plt.tight_layout()
plt.savefig("plot_D_val_loss.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot E: Final Test Accuracy Comparison
test_accs = [test_results[n]["test_acc"] * 100 for n in optimizer_names]
bar_colors = [COLORS[n] for n in optimizer_names]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(optimizer_names, test_accs, color=bar_colors, edgecolor="black", linewidth=0.8, width=0.55)
for bar, val in zip(bars, test_accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylim(min(test_accs) - 3, 101)
ax.set_title("(E) Final Test Accuracy Comparison", fontsize=13, fontweight="bold")
ax.set_xlabel("Optimizer", fontsize=11)
ax.set_ylabel("Test Accuracy (%)", fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plot_E_test_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot F: Training Time Comparison
train_times_list = [training_times[n] for n in optimizer_names]
fig, ax = plt.subplots(figsize=(9, 5))
bars2 = ax.bar(optimizer_names, train_times_list, color=bar_colors, edgecolor="black", linewidth=0.8, width=0.55)
for bar, val in zip(bars2, train_times_list):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_title("(F) Training Time Comparison", fontsize=13, fontweight="bold")
ax.set_xlabel("Optimizer", fontsize=11)
ax.set_ylabel("Training Time (seconds)", fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plot_F_training_time.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot G: Precision, Recall and F1-Score Comparison
precision_vals = [test_results[n]["precision"] * 100 for n in optimizer_names]
recall_vals = [test_results[n]["recall"] * 100 for n in optimizer_names]
f1_vals = [test_results[n]["f1"] * 100 for n in optimizer_names]

x = np.arange(len(optimizer_names))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 5))
b1 = ax.bar(x - width, precision_vals, width, label="Precision", color="#264653", edgecolor="black", linewidth=0.6)
b2 = ax.bar(x, recall_vals, width, label="Recall", color="#2a9d8f", edgecolor="black", linewidth=0.6)
b3 = ax.bar(x + width, f1_vals, width, label="F1-Score", color="#e9c46a", edgecolor="black", linewidth=0.6)

for bar in [*b1, *b2, *b3]:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.4,
            f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_title("(G) Precision, Recall & F1-Score Comparison", fontsize=13, fontweight="bold")
ax.set_xlabel("Optimizer", fontsize=11)
ax.set_ylabel("Score (%)", fontsize=11)
ax.set_xticks(x)
ax.set_xticklabels(optimizer_names)
ax.legend(fontsize=10)
ax.set_ylim(min(precision_vals + recall_vals + f1_vals) - 3, 102)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plot_G_prec_rec_f1.png", dpi=150, bbox_inches="tight")
plt.close()

# Identify best optimizer
best_opt = max(test_results, key=lambda n: test_results[n]["test_acc"])
print(f"\nBest-performing optimizer: {best_opt} (Test Acc: {test_results[best_opt]['test_acc']*100:.2f}%)")

# Plot H: Confusion Matrix for Best Optimizer
cm = np.array(test_results[best_opt]["conf_mat"])
class_labels = [str(i) for i in range(10)]

fig, ax = plt.subplots(figsize=(9, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_labels, yticklabels=class_labels,
    linewidths=0.5, linecolor="gray", ax=ax,
    cbar_kws={"label": "Count"}
)
ax.set_title(f"(H) Confusion Matrix — Best Optimizer: {best_opt}", fontsize=13, fontweight="bold")
ax.set_xlabel("Predicted Digit", fontsize=11)
ax.set_ylabel("True Digit", fontsize=11)
plt.tight_layout()
plt.savefig("plot_H_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Plot I: Per-Class Accuracy for Best Optimizer
per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
fig, ax = plt.subplots(figsize=(10, 5))
digit_labels = [f"Digit {i}" for i in range(10)]
colors_per_class = plt.cm.tab10(np.linspace(0, 1, 10))
bars_pc = ax.bar(digit_labels, per_class_acc, color=colors_per_class, edgecolor="black", linewidth=0.8)
for bar, val in zip(bars_pc, per_class_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(min(per_class_acc) - 3, 101)
ax.set_title(f"(I) Per-Class Accuracy — Best Optimizer: {best_opt}", fontsize=13, fontweight="bold")
ax.set_xlabel("Digit Class", fontsize=11)
ax.set_ylabel("Classification Accuracy (%)", fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("plot_I_per_class_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()

# ── Save Results to JSON for Report Builder ─────────────────────────────────
summary_data = {
    "best_optimizer": best_opt,
    "metrics": {
        n: {
            "test_loss": test_results[n]["test_loss"],
            "test_acc": test_results[n]["test_acc"],
            "precision": test_results[n]["precision"],
            "recall": test_results[n]["recall"],
            "f1": test_results[n]["f1"],
            "training_time": training_times[n],
        }
        for n in optimizer_names
    }
}

with open("experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(summary_data, f, indent=2)

print("\n" + "="*84)
print(f"{'Optimizer':<18} {'Test Loss':>10} {'Test Acc %':>11} {'Precision %':>12} {'Recall %':>9} {'F1-Score %':>11} {'Time (s)':>10}")
print("-"*84)
for n in optimizer_names:
    r = test_results[n]
    t = training_times[n]
    print(f"{n:<18} {r['test_loss']:>10.4f} {r['test_acc']*100:>10.2f}% {r['precision']*100:>11.2f}% {r['recall']*100:>8.2f}% {r['f1']*100:>10.2f}% {t:>9.1f}s")
print("="*84)
print("\nAll experiments complete and all 9 plot images saved successfully!")
