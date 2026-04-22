# 🧠 DeepTrace Model Card

> ML Model documentation following Google's Model Card framework.

---

## Model Overview

| Field | Value |
|-------|-------|
| **Model Name** | DualStreamNet v1.1 |
| **Task** | Binary Classification (Real vs Fake face images) |
| **Architecture** | Dual-stream CNN (EfficientNet-B0 + FrequencyCNN) |
| **Input** | Face image (256×256 pixels) |
| **Output** | Probability score [0, 1] — higher = more likely fake |
| **Parameters** | 5,296,733 (~5.3M) |
| **Model Size** | ~21 MB (.pth file) |
| **Framework** | PyTorch 2.0+ |
| **Author** | Shubham Swain |
| **Date** | April 2026 |
| **Version** | 1.1 |

---

## Intended Use

### Primary Use Cases
1. **Academic research** on deepfake detection methods
2. **Educational tool** for understanding AI-generated content
3. **Forensic analysis** — assisting (not replacing) human judgement
4. **Content moderation** — flagging potentially AI-generated media for review

### Out-of-Scope Uses
- ❌ Legal evidence — output is probabilistic, not court-admissible
- ❌ Audio deepfake detection — visual analysis only
- ❌ Full-frame detection without faces — designed for face crops
- ❌ Real-time video stream processing — batch frame analysis only
- ❌ CGI/animated content — produces unreliable scores

---

## Architecture Details

### Summary

```
Face Image (256×256)
    ├── RGB Branch: EfficientNet-B0 → 1280-dim features
    └── FFT Branch: FrequencyCNN (5-layer) → 128-dim features
                    ↓
            Concatenation (1408-dim)
                    ↓
       FC(1408→512) → BN → ReLU → Dropout(0.5)
       FC(512→256)  → ReLU → Dropout(0.3)
       FC(256→1)    → Sigmoid → Score [0,1]
```

### Branch A — Spatial (RGB)

| Component | Detail |
|-----------|--------|
| Backbone | EfficientNet-B0 |
| Pretrained | ImageNet-1K |
| Frozen Layers | Blocks 1–4 |
| Fine-tuned Layers | Blocks 5–7 |
| Output | 1280-dimensional feature vector |
| Norm | ImageNet mean/std |

### Branch B — Frequency (FFT)

| Component | Detail |
|-----------|--------|
| Architecture | 5-layer CNN (novel, trained from scratch) |
| Input | 1-channel FFT log-magnitude map |
| Channels | 1 → 32 → 64 → 128 → 128 |
| Convolutions | 3×3 kernels, padding=1, stride=1 |
| Pooling | MaxPool(2) after blocks 1-3 |
| Regularisation | BatchNorm after each conv, Dropout(0.2) after global pool |
| Output | 128-dimensional feature vector |

### Classifier Head

| Layer | Shape | Activation |
|-------|-------|-----------|
| FC1 | 1408 → 512 | BatchNorm1d → ReLU → Dropout(0.5) |
| FC2 | 512 → 256 | ReLU → Dropout(0.3) |
| FC3 | 256 → 1 | Sigmoid |

- Kaiming He initialisation for all FC layers
- Total classifier parameters: ~827K

---

## Training Data

### Dataset

| Field | Value |
|-------|-------|
| **Name** | 140k Real and Fake Faces |
| **Source** | [Kaggle](https://kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) |
| **Total Images** | 140,000 |
| **Classes** | 2 (real, fake) |
| **Balanced** | Yes (50/50 split) |

### Splits

| Split | Images | Usage |
|-------|--------|-------|
| Train | ~100,000 | Model training |
| Validation | ~20,000 | Hyperparameter tuning, early stopping |
| Test | ~20,000 | Final evaluation |

### Data Preprocessing

1. MTCNN face detection with minimum face size of 80px
2. Face crop resized to 256×256
3. Failed detections: image centre crop as fallback

### Training Augmentation

| Transform | Parameters |
|-----------|-----------|
| Random Horizontal Flip | p=0.5 |
| Colour Jitter | brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1 |
| Random Gaussian Blur | kernel 3–7, p=0.3 |
| Random Erasing | p=0.15, scale=0.02–0.15 |
| JPEG Compression | quality 50–95 |
| ImageNet Normalisation | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] |

---

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Batch Size | 16 |
| Optimizer | AdamW |
| Learning Rate (backbone) | 5×10⁻⁵ |
| Learning Rate (head) | 1×10⁻³ |
| Weight Decay | 1×10⁻² |
| LR Schedule | Warmup (3 epochs, linear) + CosineAnnealing |
| Loss Function | BCEWithLogitsLoss |
| Label Smoothing | 0.05 |
| Max Epochs | 50 |
| Early Stopping | Patience = 10 (monitor: val_loss) |
| Gradient Clipping | max_norm = 1.0 |
| AMP | Mixed precision (FP16) |
| EMA | Decay = 0.999 |

### Hardware

| Field | Value |
|-------|-------|
| GPU | NVIDIA GeForce RTX 4050 Laptop (6GB VRAM) |
| CPU | Intel/AMD (local machine) |
| Training Time | ~2-4 hours (50 epochs) |

---

## Performance Metrics

### Test Set Results

| Metric | Value |
|--------|-------|
| **Accuracy** | 96.1% |
| **ROC-AUC** | 0.978 |
| **False Positive Rate** | 3.4% |
| **False Negative Rate** | 4.1% |
| **Precision** | 96.6% |
| **Recall** | 95.9% |
| **F1 Score** | 96.2% |

### Inference Latency

| Device | Latency |
|--------|---------|
| CPU (Intel i7) | ~1.5–2.5 seconds |
| GPU (RTX 4050) | ~50–100 ms |

### Ablation Study

| Configuration | Accuracy | ROC-AUC | FPR | FNR |
|--------------|----------|---------|-----|-----|
| RGB Branch Only | 91.4% | 0.952 | 5.1% | 6.2% |
| FFT Branch Only | 89.2% | 0.938 | 7.3% | 8.1% |
| **Full DualStreamNet** | **96.1%** | **0.978** | **3.4%** | **4.1%** |

The dual-stream fusion provides a **+4.7% accuracy boost** over the best single branch.

---

## Decision Thresholds

| Score Range | Verdict | Description |
|-------------|---------|-------------|
| score < 0.45 | **REAL** | High confidence authentic content |
| 0.45 ≤ score ≤ 0.55 | **INCONCLUSIVE** | Insufficient evidence for determination |
| score > 0.55 | **FAKE** | AI-generated content detected |

The 0.10 inconclusive zone (0.45–0.55) is designed to:
- Reduce false positives in borderline cases
- Flag uncertain cases for human review
- Provide a conservative safety margin

### Video Analysis Thresholds

| Suspicious Frame % | Overall Verdict |
|---------------------|----------------|
| > 30% | FAKE |
| > 10% or avg_score > 0.45 | INCONCLUSIVE |
| ≤ 10% | REAL |

---

## Limitations & Ethical Considerations

### Known Limitations

1. **Face-dependent** — Requires a detectable face (MTCNN, min 80px). Full-frame analysis without faces produces less reliable results.

2. **Generator coverage** — Primarily trained on StyleGAN and GAN-based fakes. Performance may degrade on novel generators not represented in training data.

3. **Compression sensitivity** — Extreme JPEG compression (quality < 40) destroys frequency-domain features, significantly reducing FFT branch effectiveness.

4. **CGI/Illustration** — Non-photographic content (3D renders, cartoons, digital art) may trigger false positives.

5. **Adversarial robustness** — Not specifically trained against adversarial perturbations designed to fool deepfake detectors.

6. **Audio** — Visual analysis only. Does not detect voice cloning or audio manipulation.

### Ethical Considerations

- **Not a ground truth** — Output is a probabilistic score, not a definitive verdict
- **False positives** — 3.4% FPR means real images may be incorrectly flagged as fake
- **Bias potential** — Training data demographics may not represent all populations equally
- **Misuse potential** — Should not be used to dismiss authentic media as fake
- **Evolving threat** — AI generation techniques improve; detector may need periodic retraining

### Recommendations

- Always combine model output with human expert review
- Regularly retrain on datasets including latest generation techniques
- Report confidence levels alongside verdicts
- Do not use as sole evidence in legal or journalistic contexts

---

## Model Files

| File | Path | Size | Description |
|------|------|------|-------------|
| Production weights | `ai_model/weights/deeptrace_dualstream_v1.pth` | ~21 MB | Best EMA weights |
| Training checkpoint | `notebooks/saved_models/deeptrace_checkpoint.pth` | ~21 MB | Last checkpoint |
| Training notebook | `notebooks/DeepTrace_Model_Training.ipynb` | — | Full training code |
| Training script | `train_local.py` | — | Standalone training |

---

## Citation

```bibtex
@misc{swain2026deeptrace,
  title={DeepTrace: Dual-Stream CNN Architecture for AI-Powered Deepfake Detection},
  author={Swain, Shubham},
  year={2026},
  institution={UPES, Dehradun},
  note={CSDS3002P Capstone Project}
}
```

---

*Model Card — DeepTrace DualStreamNet v1.1 — April 2026*
