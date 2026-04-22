"""
DeepTrace — Local Model Training Script
========================================
Trains DualStreamNet on the 140k Real vs Fake Faces dataset.
Optimised for RTX 4050 (6GB VRAM).

Usage:
    .venv\Scripts\python.exe train_local.py

Author: Shubham Swain | UPES, Dehradun | CSDS3002P
"""

import os
import sys
import io
import gc
import copy
import time
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from torchvision import transforms, models

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, accuracy_score, f1_score
)
from sklearn.manifold import TSNE
from tqdm.auto import tqdm
from PIL import Image
import cv2

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

SEED = 42

# Training hyperparameters
NUM_EPOCHS              = 50
EARLY_STOPPING_PATIENCE = 10
BATCH_SIZE              = 16      # Reduced for 6GB VRAM
NUM_WORKERS             = 4
INPUT_SIZE              = 256
LR_BACKBONE             = 5e-5
LR_FREQ_BRANCH          = 5e-4
LR_CLASSIFIER           = 1e-3
WEIGHT_DECAY            = 1e-4
GRADIENT_CLIP_NORM      = 1.0
LABEL_SMOOTHING         = 0.05
WARMUP_EPOCHS           = 3
EMA_DECAY               = 0.999

# Set to a number (e.g. 5000) for quick test run, None for full dataset
MAX_SAMPLES = None

# Output directories
SAVE_DIR = PROJECT_ROOT / 'saved_models'
PLOTS_DIR = PROJECT_ROOT / 'training_plots'
WEIGHTS_DIR = PROJECT_ROOT / 'ai_model' / 'weights'

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ═══════════════════════════════════════════════════════════════════
# REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


# ═══════════════════════════════════════════════════════════════════
# FFT TRANSFORM
# ═══════════════════════════════════════════════════════════════════

class FFTTransform:
    """Convert RGB image -> FFT log-magnitude map with Hanning window."""
    def __init__(self, target_size=(256, 256)):
        self.target_size = target_size

    def __call__(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image.resize(self.target_size, Image.BILINEAR))
        elif isinstance(image, np.ndarray):
            image = np.array(Image.fromarray(image).resize(self.target_size, Image.BILINEAR))

        if image.ndim == 3:
            gray = (0.299 * image[:,:,0].astype(np.float64) +
                    0.587 * image[:,:,1].astype(np.float64) +
                    0.114 * image[:,:,2].astype(np.float64))
        else:
            gray = image.astype(np.float64)

        h, w = gray.shape
        window = np.outer(np.hanning(h), np.hanning(w))
        gray_windowed = gray * window

        f = np.fft.fft2(gray_windowed)
        f_shifted = np.fft.fftshift(f)
        magnitude = np.log(np.abs(f_shifted) + 1.0)

        m_min, m_max = magnitude.min(), magnitude.max()
        if m_max - m_min > 1e-8:
            magnitude = (magnitude - m_min) / (m_max - m_min)
        else:
            magnitude = np.zeros_like(magnitude)

        return torch.from_numpy(magnitude).float().unsqueeze(0)


# ═══════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════

class FrequencyCNN(nn.Module):
    """Enhanced 5-layer CNN on FFT magnitude maps."""
    def __init__(self, out_features=128):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, out_features, 3, padding=1), nn.BatchNorm2d(out_features), nn.ReLU(True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)
        x = self.dropout(x)
        return torch.flatten(x, 1)


class EfficientNetBranch(nn.Module):
    """EfficientNet-B0 backbone -> 1280-dim spatial features."""
    FEATURE_DIM = 1280

    def __init__(self, pretrained=True, freeze_blocks=4):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        self.backbone.classifier = nn.Identity()
        self._freeze_early_blocks(freeze_blocks)

    def _freeze_early_blocks(self, n):
        for param in self.backbone.features[0].parameters():
            param.requires_grad = False
        for i in range(1, min(n + 1, len(self.backbone.features))):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = False

    def forward(self, x):
        return self.backbone(x)

    def get_last_conv_layer(self):
        return self.backbone.features[-1]


class DualStreamNet(nn.Module):
    """Enhanced dual-stream CNN for deepfake detection."""
    def __init__(self, pretrained=True, freeze_blocks=4, freq_features=128):
        super().__init__()
        self.rgb_branch = EfficientNetBranch(pretrained, freeze_blocks)
        self.freq_branch = FrequencyCNN(freq_features)

        fused_dim = EfficientNetBranch.FEATURE_DIM + freq_features
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )
        self.sigmoid = nn.Sigmoid()
        self._init_classifier()

    def _init_classifier(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, rgb, fft):
        f_rgb = self.rgb_branch(rgb)
        f_freq = self.freq_branch(fft)
        f_combined = torch.cat([f_rgb, f_freq], dim=1)
        logits = self.classifier(f_combined)
        return self.sigmoid(logits)

    def forward_logits(self, rgb, fft):
        f_rgb = self.rgb_branch(rgb)
        f_freq = self.freq_branch(fft)
        f_combined = torch.cat([f_rgb, f_freq], dim=1)
        return self.classifier(f_combined)

    def get_features(self, rgb, fft):
        f_rgb = self.rgb_branch(rgb)
        f_freq = self.freq_branch(fft)
        return torch.cat([f_rgb, f_freq], dim=1)


# ═══════════════════════════════════════════════════════════════════
# EMA (Exponential Moving Average)
# ═══════════════════════════════════════════════════════════════════

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]


# ═══════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════

class DeepfakeDataset(Dataset):
    """Dual-stream deepfake dataset: returns (rgb, fft, label)."""
    def __init__(self, root_dir, transform=None, max_samples=None):
        self.root_dir = root_dir
        self.transform = transform
        self.fft_transform = FFTTransform(target_size=(INPUT_SIZE, INPUT_SIZE))
        self.samples = []

        exts = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')

        real_dir = os.path.join(root_dir, 'real')
        if os.path.exists(real_dir):
            for f in sorted(os.listdir(real_dir)):
                if f.lower().endswith(exts):
                    self.samples.append((os.path.join(real_dir, f), 0))

        fake_dir = os.path.join(root_dir, 'fake')
        if os.path.exists(fake_dir):
            for f in sorted(os.listdir(fake_dir)):
                if f.lower().endswith(exts):
                    self.samples.append((os.path.join(fake_dir, f), 1))

        random.shuffle(self.samples)
        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

        real_count = sum(1 for _, l in self.samples if l == 0)
        fake_count = sum(1 for _, l in self.samples if l == 1)
        print(f'  Loaded {len(self.samples):,} samples '
              f'(real={real_count:,}, fake={fake_count:,}) from {root_dir}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            if image.size[0] < 10 or image.size[1] < 10:
                raise ValueError('Image too small')
        except Exception:
            image = Image.new('RGB', (INPUT_SIZE, INPUT_SIZE), (128, 128, 128))

        fft_tensor = self.fft_transform(image)

        if self.transform:
            rgb_tensor = self.transform(image)
        else:
            rgb_tensor = transforms.Compose([
                transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
                transforms.ToTensor(),
            ])(image)

        return rgb_tensor, fft_tensor, torch.tensor(label, dtype=torch.float32)


# ═══════════════════════════════════════════════════════════════════
# AUGMENTATION
# ═══════════════════════════════════════════════════════════════════

class JPEGCompress:
    def __init__(self, quality_range=(30, 95), p=0.3):
        self.quality_range = quality_range
        self.p = p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        JPEGCompress(quality_range=(30, 95), p=0.3),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.05),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.08),
        transforms.RandomGrayscale(p=0.05),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ═══════════════════════════════════════════════════════════════════
# TRAINING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def smooth_labels(labels, smoothing=0.05):
    return labels * (1.0 - smoothing) + 0.5 * smoothing


def train_epoch(model, loader, criterion, optimizer, scaler, device,
                ema=None, clip_norm=1.0, label_smoothing=0.05):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc='  Train', leave=False, ncols=100)
    for rgb, fft, labels in pbar:
        rgb = rgb.to(device, non_blocking=True)
        fft = fft.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        smooth = smooth_labels(labels, label_smoothing)
        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type='cuda', enabled=True):
            logits = model.forward_logits(rgb, fft)
            loss = criterion(logits, smooth)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()

        if ema:
            ema.update()

        running_loss += loss.item() * rgb.size(0)
        with torch.no_grad():
            scores = torch.sigmoid(logits)
        predicted = (scores > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{correct/total:.3f}'})

    return running_loss / total, correct / total


@torch.no_grad()
def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_scores = []
    all_labels = []

    for rgb, fft, labels in tqdm(loader, desc='  Val  ', leave=False, ncols=100):
        rgb = rgb.to(device, non_blocking=True)
        fft = fft.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        with autocast(device_type='cuda', enabled=True):
            logits = model.forward_logits(rgb, fft)
            loss = criterion(logits, labels)

        running_loss += loss.item() * rgb.size(0)
        scores = torch.sigmoid(logits)
        predicted = (scores > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        all_scores.extend(scores.cpu().numpy().flatten())
        all_labels.extend(labels.cpu().numpy().flatten())

    return running_loss / total, correct / total, np.array(all_scores), np.array(all_labels)


# ═══════════════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def denormalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    t = tensor.clone()
    for c, m, s in zip(t, mean, std):
        c.mul_(s).add_(m)
    return t.clamp(0, 1)


def plot_training_curves(history, plots_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    epochs_range = range(1, len(history['train_loss']) + 1)

    axes[0,0].plot(epochs_range, history['train_loss'], 'b-', lw=2, label='Train')
    axes[0,0].plot(epochs_range, history['val_loss'], 'r-', lw=2, label='Val')
    axes[0,0].fill_between(epochs_range, history['train_loss'], alpha=0.1, color='blue')
    axes[0,0].fill_between(epochs_range, history['val_loss'], alpha=0.1, color='red')
    axes[0,0].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(epochs_range, history['train_acc'], 'b-', lw=2, label='Train')
    axes[0,1].plot(epochs_range, history['val_acc'], 'r-', lw=2, label='Val')
    axes[0,1].axhline(y=0.96, color='green', ls='--', alpha=0.5, label='96% target')
    axes[0,1].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0,1].legend(); axes[0,1].set_ylim([0.5, 1.05]); axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(epochs_range, history['val_f1'], 'g-', lw=2.5, marker='o', ms=3)
    axes[1,0].set_title('Validation F1', fontsize=14, fontweight='bold')
    axes[1,0].grid(True, alpha=0.3)

    axes[1,1].plot(epochs_range, history['lr'], 'purple', lw=2)
    axes[1,1].set_title('Learning Rate (Warmup + Cosine)', fontsize=14, fontweight='bold')
    axes[1,1].set_yscale('log'); axes[1,1].grid(True, alpha=0.3)

    plt.suptitle('DualStreamNet Training Progress', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(plots_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {plots_dir / "training_curves.png"}')


def plot_confusion_matrix(test_labels, test_preds, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cm = confusion_matrix(test_labels, test_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'],
                ax=axes[0], annot_kws={'size': 18})
    axes[0].set_title('Counts', fontsize=14, fontweight='bold')

    cm_norm = confusion_matrix(test_labels, test_preds, normalize='true')
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'],
                ax=axes[1], annot_kws={'size': 18}, vmin=0, vmax=1)
    axes[1].set_title('Normalized', fontsize=14, fontweight='bold')

    plt.suptitle('Confusion Matrix', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {plots_dir / "confusion_matrix.png"}')
    return cm


def plot_roc_pr(test_labels, test_scores, plots_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    fpr_arr, tpr_arr, _ = roc_curve(test_labels, test_scores)
    roc_auc_val = auc(fpr_arr, tpr_arr)
    axes[0].plot(fpr_arr, tpr_arr, 'b-', lw=2.5, label=f'AUC = {roc_auc_val:.4f}')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].fill_between(fpr_arr, tpr_arr, alpha=0.15, color='blue')
    axes[0].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=12); axes[0].grid(True, alpha=0.3)

    precision, recall, _ = precision_recall_curve(test_labels, test_scores)
    pr_auc_val = auc(recall, precision)
    axes[1].plot(recall, precision, 'r-', lw=2.5, label=f'AP = {pr_auc_val:.4f}')
    axes[1].fill_between(recall, precision, alpha=0.15, color='red')
    axes[1].set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=12); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plots_dir / 'roc_pr_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {plots_dir / "roc_pr_curves.png"}')
    return roc_auc_val, pr_auc_val


def plot_score_distribution(test_labels, test_scores, plots_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(test_scores[test_labels == 0], bins=50, alpha=0.6, color='#16A34A', label='REAL', density=True)
    ax.hist(test_scores[test_labels == 1], bins=50, alpha=0.6, color='#DC2626', label='FAKE', density=True)
    ax.axvline(x=0.5, color='black', ls='--', lw=2, label='Decision Boundary')
    ax.axvspan(0.45, 0.55, alpha=0.15, color='orange', label='INCONCLUSIVE Zone')
    ax.set_title('Score Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / 'score_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {plots_dir / "score_distribution.png"}')


def plot_threshold_analysis(test_labels, test_scores, plots_dir):
    thresholds = np.arange(0.30, 0.75, 0.01)
    f1s = [f1_score(test_labels, (test_scores > t).astype(int), zero_division=0) for t in thresholds]
    accs = [accuracy_score(test_labels, (test_scores > t).astype(int)) for t in thresholds]

    best_idx = np.argmax(f1s)
    best_t = thresholds[best_idx]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(thresholds, accs, 'b-', lw=2, label='Accuracy')
    ax.plot(thresholds, f1s, 'g-', lw=2, label='F1 Score')
    ax.axvline(x=best_t, color='red', ls='--', label=f'Best={best_t:.2f}')
    ax.set_title(f'Threshold Analysis (Best F1={f1s[best_idx]:.4f} at {best_t:.2f})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots_dir / 'threshold_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {plots_dir / "threshold_analysis.png"}')
    return best_t


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    set_seed(SEED)

    # ── Device setup ────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 60)
    print('DeepTrace -- Local Training')
    print('=' * 60)
    print(f'Device:    {device}')
    if torch.cuda.is_available():
        print(f'GPU:       {torch.cuda.get_device_name(0)}')
        print(f'VRAM:      {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    print(f'Batch:     {BATCH_SIZE}')
    print(f'Workers:   {NUM_WORKERS}')
    print(f'Max Samp:  {MAX_SAMPLES or "ALL"}')

    # ── Download dataset ────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 1: Dataset')
    print(f'{"="*60}')

    import kagglehub
    print('Downloading 140k Real and Fake Faces from Kaggle...')
    dataset_path = kagglehub.dataset_download('xhlulu/140k-real-and-fake-faces')
    print(f'Dataset path: {dataset_path}')

    DATA_ROOT = os.path.join(dataset_path, 'real_vs_fake', 'real-vs-fake')
    if not os.path.exists(DATA_ROOT):
        for root, dirs, files in os.walk(dataset_path):
            if 'train' in dirs and 'valid' in dirs and 'test' in dirs:
                DATA_ROOT = root
                break

    TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
    VALID_DIR = os.path.join(DATA_ROOT, 'valid')
    TEST_DIR  = os.path.join(DATA_ROOT, 'test')

    print(f'\nLoading datasets...')
    train_dataset = DeepfakeDataset(TRAIN_DIR, transform=get_train_transform(), max_samples=MAX_SAMPLES)
    val_dataset   = DeepfakeDataset(VALID_DIR, transform=get_val_transform(),   max_samples=MAX_SAMPLES)
    test_dataset  = DeepfakeDataset(TEST_DIR,  transform=get_val_transform(),   max_samples=MAX_SAMPLES)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

    print(f'\n  Train: {len(train_dataset):>7,}  ({len(train_loader)} batches)')
    print(f'  Valid: {len(val_dataset):>7,}  ({len(val_loader)} batches)')
    print(f'  Test:  {len(test_dataset):>7,}  ({len(test_loader)} batches)')

    # ── Model ───────────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 2: Model')
    print(f'{"="*60}')

    model = DualStreamNet(pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params:     {total_params:>10,}')
    print(f'Trainable params: {trainable:>10,}')
    print(f'Model size:       {total_params * 4 / 1e6:.1f} MB')

    # ── Optimizer + Scheduler ───────────────────────────────────────
    param_groups = [
        {'params': [p for p in model.rgb_branch.parameters() if p.requires_grad], 'lr': LR_BACKBONE},
        {'params': list(model.freq_branch.parameters()), 'lr': LR_FREQ_BRANCH},
        {'params': list(model.classifier.parameters()), 'lr': LR_CLASSIFIER},
    ]
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    warmup_sched = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - WARMUP_EPOCHS, eta_min=1e-7)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[WARMUP_EPOCHS])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0]).to(device))
    scaler = GradScaler(device='cuda')
    ema = EMA(model, decay=EMA_DECAY)

    # ── Training loop ───────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 3: Training')
    print(f'{"="*60}')

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'lr': []}
    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_val_f1 = 0.0
    patience_counter = 0
    best_model_state = None

    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()
        print(f'\nEpoch {epoch}/{NUM_EPOCHS}')

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            ema=ema, clip_norm=GRADIENT_CLIP_NORM, label_smoothing=LABEL_SMOOTHING
        )

        ema.apply_shadow()
        val_loss, val_acc, val_scores, val_labels = validate_epoch(model, val_loader, criterion, device)
        ema.restore()

        val_preds = (val_scores > 0.5).astype(int)
        val_f1 = f1_score(val_labels, val_preds)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)

        elapsed = time.time() - epoch_start
        gpu_mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

        print(f'  Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}')
        print(f'  Val   Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  F1: {val_f1:.4f}  '
              f'LR: {current_lr:.2e}  Time: {elapsed:.0f}s  VRAM: {gpu_mem:.1f}GB')

        improved = val_loss < best_val_loss - 1e-4 or \
                   (abs(val_loss - best_val_loss) < 1e-4 and val_acc > best_val_acc)

        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = val_f1
            patience_counter = 0
            ema.apply_shadow()
            best_model_state = copy.deepcopy(model.state_dict())
            ema.restore()
            print(f'  >> Best model! Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f}')
        else:
            patience_counter += 1
            print(f'  -- No improvement ({patience_counter}/{EARLY_STOPPING_PATIENCE})')
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f'\n  Early stopping at epoch {epoch}')
                break

        # Clear GPU cache periodically
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.time() - start_time
    print(f'\nTraining complete in {total_time/60:.1f} minutes')
    print(f'Best: Loss={best_val_loss:.4f} Acc={best_val_acc:.4f} F1={best_val_f1:.4f}')

    if best_model_state:
        model.load_state_dict(best_model_state)
        print('Best EMA model weights restored')

    # ── Evaluation ──────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 4: Test Evaluation')
    print(f'{"="*60}')

    test_loss, test_acc, test_scores, test_labels = validate_epoch(model, test_loader, criterion, device)
    test_preds = (test_scores > 0.5).astype(int)
    test_f1 = f1_score(test_labels, test_preds)

    print(f'  Test Loss:     {test_loss:.4f}')
    print(f'  Test Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)')
    print(f'  Test F1:       {test_f1:.4f}')
    print()
    print(classification_report(test_labels, test_preds, target_names=['REAL', 'FAKE'], digits=4))

    # ── Plots ───────────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 5: Generating Plots')
    print(f'{"="*60}')

    PLOTS_DIR.mkdir(exist_ok=True)
    plot_training_curves(history, PLOTS_DIR)
    cm = plot_confusion_matrix(test_labels, test_preds, PLOTS_DIR)
    roc_auc_val, pr_auc_val = plot_roc_pr(test_labels, test_scores, PLOTS_DIR)
    plot_score_distribution(test_labels, test_scores, PLOTS_DIR)
    best_threshold = plot_threshold_analysis(test_labels, test_scores, PLOTS_DIR)

    # ── Save Model ──────────────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Step 6: Saving Model')
    print(f'{"="*60}')

    SAVE_DIR.mkdir(exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = SAVE_DIR / 'deeptrace_dualstream_v1.pth'
    torch.save(model.state_dict(), model_path)
    model_size = os.path.getsize(model_path) / 1e6
    print(f'  Model weights: {model_path} ({model_size:.1f} MB)')

    # Also copy to the default weights location for the app
    import shutil
    weights_path = WEIGHTS_DIR / 'deeptrace_dualstream_v1.pth'
    shutil.copy(model_path, weights_path)
    print(f'  Copied to:     {weights_path}')

    checkpoint_path = SAVE_DIR / 'deeptrace_checkpoint.pth'
    torch.save({
        'epoch': len(history['train_loss']),
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
        'best_val_acc': best_val_acc,
        'best_val_f1': best_val_f1,
        'history': history,
    }, checkpoint_path)
    print(f'  Checkpoint:    {checkpoint_path}')

    # ── Final Summary ───────────────────────────────────────────────
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    print(f'\n{"="*60}')
    print('FINAL SUMMARY')
    print(f'{"="*60}')
    print(f'  Model:            DualStreamNet v1.1 (Enhanced)')
    print(f'  Parameters:       {total_params:,}')
    print(f'  Best Val Acc:     {best_val_acc:.4f}')
    print(f'  Best Val F1:      {best_val_f1:.4f}')
    print(f'  Test Accuracy:    {test_acc:.4f}')
    print(f'  Test F1:          {test_f1:.4f}')
    print(f'  ROC-AUC:          {roc_auc_val:.4f}')
    print(f'  PR-AUC:           {pr_auc_val:.4f}')
    print(f'  FPR:              {fpr:.4f}')
    print(f'  FNR:              {fnr:.4f}')
    print(f'  Optimal Threshold:{best_threshold:.2f}')
    print(f'  Model Size:       {model_size:.1f} MB')
    print(f'  Training Time:    {total_time/60:.1f} min')
    print(f'  Plots saved to:   {PLOTS_DIR}')
    print(f'  Model saved to:   {weights_path}')
    print(f'{"="*60}')
    print('DONE! Model is ready for inference.')
    print(f'Run: .venv\\Scripts\\streamlit.exe run streamlit_app/app.py')


if __name__ == '__main__':
    main()
