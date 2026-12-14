# Vision Transformer for DeepFake Detection

A PyTorch implementation of a Vision Transformer (ViT) for high-accuracy deepfake image detection. The framework utilizes a two-stage paradigm: **Masked Image Modeling (MIM) self-supervised pretraining** followed by **supervised transfer learning** with **Grad-CAM interpretability visualization**.

[![CI](https://github.com/JomainaAhmed/deepfake-detection-vit/actions/workflows/ci.yml/badge.svg)](https://github.com/JomainaAhmed/deepfake-detection-vit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Pipeline Overview

```mermaid
flowchart LR
    A["CelebA Dataset<br/>(~160K Images)"] --> B["Stage 1: MIM Pretraining<br/>(75% Masking + Transformer Decoder)"]
    B --> C["Pretrained Backbone<br/>(Feature Extraction)"]
    D["DFDC Dataset<br/>(Train / Val / Test)"] --> E["Stage 2: Fine-Tuning<br/>(Unfreeze Top 4 Layers + Head)"]
    C --> E
    E --> F["Fine-Tuned ViT Model<br/>(85.7% Test Accuracy)"]
    G["Query Image"] --> H["Stage 3: Inference & Grad-CAM"]
    F --> H
    H --> I["Classification Prediction<br/>(REAL / FAKE + Probability)"]
    H --> J["Explainability Maps<br/>(Manipulated Region Heatmaps)"]
```

---

## Key Outcomes & Benchmark Performance

Results on a balanced, frame-level **Deepfake Detection Challenge (DFDC)** face-image split (prior baseline run; re-run `fine_tuning.py` after updating data/weights and record the run metadata below):

> **Run Metadata (update after re-running on current code):** `Commit: <git-sha>` | `Seed: 42` | `GPU: <gpu-model>` | `Training Time: <duration>`

| Metric | Result | Description |
|---|---|---|
| **Test Accuracy** | **85.70%** | Overall classification accuracy on 10,905 DFDC test images |
| **ROC-AUC** | **0.9363** | Area under the ROC curve measuring discrimination capability |
| **Weighted F1-Score** | **0.86** | Harmonic mean of precision and recall across both classes |
| **Average Test Loss** | **0.3333** | Cross-entropy loss on the unseen test split |

### Detailed Test Classification Report

```text
              Precision    Recall    F1-Score   Support
   0 (FAKE)      0.88       0.83       0.85      5,492
   1 (REAL)      0.84       0.88       0.86      5,413

   Accuracy                            0.86     10,905
  Macro Avg      0.86       0.86       0.86     10,905
Weighted Avg     0.86       0.86       0.86     10,905

Confusion Matrix:
[[4563  929]   <- 4,563 True Fakes,  929 False Reals
 [ 641 4772]]  <-   641 False Fakes, 4,772 True Reals
```

---

## Quickstart (3 Steps)

### 1. Environment Setup

```bash
git clone https://github.com/JomainaAhmed/deepfake-detection-vit.git
cd deepfake-detection-vit
pip install -r requirements.txt
```

### 2. Verify Scaffolding

Ensure the required project directories exist:
```bash
python -c "import os; [os.makedirs(d, exist_ok=True) for d in ['data', 'models', 'checkpoints', 'results', 'visualizations', 'example_images']]"
```

### 3. Run Inference

Download the fine-tuned weights from [GitHub Releases](https://github.com/JomainaAhmed/deepfake-detection-vit/releases) into `models/` (or train locally), place a face-cropped sample image in `example_images/sample_fake.jpg`, and run inference on an image or directory:
```bash
python infer.py --image example_images/sample_fake.jpg --model_path models/More_than_Base_Finetuned_15_Last_4.pt
```

---

## Project Structure

```
deepfake-detection-vit/
├── .github/workflows/ci.yml  # GitHub Actions CI (Python 3.10 & 3.12 pytest)
├── assets/                   # README figures (loss curves, sample Grad-CAM outputs)
├── checkpoints/              # Saved model checkpoints (*.pth)
├── data/
│   ├── pretraining/          # CelebA dataset split for pretraining
│   └── finetuning/
│       ├── Train/            # DFDC Train split (FAKE/ and REAL/ subfolders)
│       ├── Validation/       # DFDC Validation split
│       └── Test/             # DFDC Test split
├── example_images/           # Sample test images
├── models/                   # Final saved model weights (*.pth, *.pt)
├── results/                  # Generated Grad-CAM output heatmaps
├── visualizations/           # Pretraining reconstruction visual outputs
├── check_split_leakage.py    # Video-ID & DFDC original-source overlap check across splits
├── checkpointing.py          # Safe checkpoint & model-bundle management (weights_only=True)
├── dataloaders.py            # Shared augmentation/eval transforms and PyTorch DataLoaders
├── evaluate.py               # Cross-dataset / standalone split evaluation CLI
├── fine_tuning.py            # Supervised fine-tuning CLI with ablations & best-ckpt eval
├── grad_cam.py               # ViT Grad-CAM and gradient-weighted Attention Rollout
├── infer.py                  # Single-image and batch inference + explainability CLI
├── pre_training.py           # Self-supervised Masked Image Modeling training CLI
├── train_utils.py            # Seeding, AdamW parameter groups, warmup+cosine LR, grad clipping
├── vision_transformer.py     # ViT architecture (PatchEmbedding, Encoder, Decoder, MIMHead, Classifier)
├── visualization.py          # Real-time patch reconstruction and loss visualizer
├── tests/                    # Pytest unit test suite
├── requirements.txt          # Python dependencies
├── requirements-dev.txt      # Development/test dependencies
├── LICENSE
└── README.md
```

---

## Detailed Workflow & Expected Outcomes

### Stage 1: Self-Supervised Pretraining (MIM)

Pretrains the Vision Transformer on unlabelled face images using Masked Image Modeling (75% random patch masking).

```bash
python pre_training.py --epochs 4 --batch_size 120 --lr 1e-4
```

Optional CLI flags include `--data_dir`, `--weight_decay`, `--mask_ratio`, `--norm_pix`, `--projection_head_mode {linear,conv}`, `--vis_every`, `--resume`, `--checkpoint_path`, `--seed`, and `--num_workers`.

#### Key Configuration (`pre_training.py`):
```python
class Config:
    batch_size = 120
    epoch = 4
    embedding_dim = 896
    num_transformer_layers = 12
    num_decoder_layers = 2
    num_heads = 14
    mask_ratio = 0.75
    projection_head_mode = "linear"
    learning_rate = 1e-4
```

#### Expected Outcomes of Stage 1:
1. **Learned Representations**: The encoder learns robust geometric and facial semantics by reconstructing the 75% missing pixels through the 2-layer transformer decoder with warmup + cosine LR decay and gradient clipping.
2. **Reconstruction Visualizations**: Saved to `visualizations/recon_step_*.png` every 250 steps (2×3 grid):
   - Panel 1: Original input face
   - Panel 2: Reconstructed image patches
   - Panel 3: Mean absolute difference heatmap
   - Panel 4: True patch mask (white = masked tokens)
   - Panel 5: Pixel value distribution histogram
   - Panel 6: Step, loss, and prediction value range summary
3. **Loss Progression**: `visualizations/loss_curve_step_*.png` tracking MSE convergence.
4. **Saved Weights**: `models/Spatial_Only_More_than_Base_PreTrained_4.pth`.

---

### Stage 2: Supervised Fine-Tuning

Transfers the pretrained backbone onto the Deepfake Detection Challenge (DFDC) dataset.

```bash
python fine_tuning.py --epochs 15 --batch_size 64 --lr 1e-5 --unfreeze_layers 4
```

Optional CLI flags include `--data_dir`, `--init_mode {mim,scratch,imagenet}`, `--weight_decay`, `--pretrained_path`, `--weighted_loss`, `--resume`, `--checkpoint_path`, `--seed`, and `--num_workers`.

#### Transfer Learning Strategy:
1. **Load Pretrained Weights**: Imports spatial patch embeddings and early encoder layers.
2. **Class Token Injection**: Appends a learnable classification token to the sequence with position embeddings.
3. **Layer Freezing**: Freezes only the first 8 transformer encoder blocks (kept in `eval()` mode during training so dropout does not fire in frozen layers); `patch_and_embed` (patch projection, `position_embed`, and `class_embed`) and the top 4 encoder blocks remain trainable.
4. **Head Training**: Trains a LayerNorm + Linear binary classification head with warmup + cosine LR scheduling and best-validation checkpoint tracking.

#### Key Configuration (`fine_tuning.py`):
```python
class Config:
    batch_size = 64
    epoch = 15
    learning_rate = 1e-5
    unfreezed_transformer_layers = 4
    pretrained_model_state_dict = 'Spatial_Only_More_than_Base_PreTrained_4.pth'
    resume_training = False
```

#### Expected Outcomes of Stage 2:
1. **Validation Feedback**: Per-epoch validation loss and accuracy evaluated deterministically (aspect-preserving `Resize` + `CenterCrop`).
2. **Saved Models**: Saves the best-validation bundle to `models/More_than_Base_Finetuned_15_Last_4_best.pt` and the final epoch bundle to `models/More_than_Base_Finetuned_15_Last_4.pt` (including model config and `class_to_idx`).
3. **Comprehensive Evaluation**: Automatically loads the best-validation checkpoint and runs test evaluation outputting:
   - Test Accuracy and Loss
   - Precision, Recall, and F1-Scores for each class
   - Confusion Matrix
   - ROC-AUC score

---

### Stage 3: Inference & Explainability with Grad-CAM

Runs prediction on a single image or a directory of images and produces interpretability visual maps highlighting why the model made its decision.

```bash
python infer.py --image example_images/sample_fake.jpg --model_path models/More_than_Base_Finetuned_15_Last_4.pt
```

#### Additional CLI Flags:
- `--image`: Path to a JPEG/PNG image or a directory of images for batch inference.
- `--model_path`: Path to saved model bundle or state dict.
- `--cam_method`: Explainability method (`grad_cam` or `attention_rollout`).
- `--explain_fake`: Force explainability map to highlight suspicious/manipulated facial features (`FAKE`) even if predicted `REAL`.
- `--output_dir`: Directory where visualization images are saved (default: `results`).
- `--no_vis`: Skip generating visualization plots for faster batch predictions.
- `--json_out`: Optional path to export prediction results as JSON.

#### Python API Integration:
```python
import checkpointing
import vision_transformer
from infer import predict_and_save

state_dict, saved_config, class_to_idx = checkpointing.load_model_bundle(
    'models/More_than_Base_Finetuned_15_Last_4.pt', map_location='cpu'
)
cfg = saved_config or {}
model = vision_transformer.ViT(
    img_size=cfg.get('img_size', 224),
    patch_size=cfg.get('patch_size', 16),
    embedding_dim=cfg.get('embedding_dim', 896),
    num_heads=cfg.get('num_heads', 14),
    num_transformer_layers=cfg.get('num_transformer_layers', 12),
    phase='finetuning',
    num_classes=cfg.get('num_classes', 2),
)
model.load_state_dict_compat(state_dict)

prediction, confidence, probabilities, cam, output_path = predict_and_save(
    model,
    image_path='example_images/sample_fake.jpg'
)

print(f"Outcome: {prediction} with {confidence * 100:.2f}% confidence")
```

#### Expected Outcomes of Stage 3:
1. **Terminal Console Output (illustrative example)**:
   ```text
   --- Prediction Results ---
   Image: example_images/sample_fake.jpg
   Prediction: FAKE
   Confidence: 94.80%
   FAKE probability (Class 0): 0.9480
   REAL probability (Class 1): 0.0520
   ```
2. **Saved Interpretability Artifacts** (in `results/`):
   - `original_<name>_<timestamp>.png`: Preprocessed input image.
   - `heatmap_overlay_<name>_<timestamp>.png`: Attention heatmap superimposed over the face (warm/red colors denote regions driving the decision).
   - `heatmap_only_<name>_<timestamp>.png`: Standalone intensity heatmap with a normalized colorbar.
   - `combined_<name>_<timestamp>.png`: Complete side-by-side diagnostic panel suitable for reports and papers.

#### What the Visualizations Mean:
Heatmaps show which patches most influenced the prediction. They are a debugging aid, not proof of specific artifacts.

---

## Model Specifications

| Component | Default Configuration |
|---|---|
| **Image Resolution** | $224 \times 224$ pixels |
| **Patch Resolution** | $16 \times 16$ pixels ($14 \times 14 = 196$ patches) |
| **Embedding Dimension ($D$)** | $896$ |
| **Encoder Depth** | $12$ Transformer Blocks |
| **Decoder Depth (Pretraining)** | $2$ Transformer Blocks |
| **Multi-Head Attention** | $14$ Heads (64 dims/head) |
| **MLP Hidden Dimension** | $3,072$ |
| **Masking Ratio** | $75\%$ random patch masking |
| **CLS Token Position** | Appended at the end of the sequence (`index -1` / `N - 1`, unlike standard ViT which prepends at `index 0`) |
| **Total Parameters** | $\approx 120\text{M}$ |

---

## Dataset Preparation

1. **Pretraining (`data/pretraining/`)**: Unlabeled face images (CelebA training split or folder of face crops).
2. **Fine-Tuning (`data/finetuning/{Train,Validation,Test}/{FAKE,REAL}/`)**: Face-cropped frames extracted from DFDC videos and organized by class subfolder.
3. **Split Integrity Check**: To verify there is no source-video overlap across `Train`, `Validation`, and `Test` (assuming `<videoid>_<frame>.<ext>` filenames and grouping fake videos with their DFDC `metadata.json` `original` source video), run:
   ```bash
   python check_split_leakage.py --data_dir data/finetuning --metadata_json path/to/metadata.json
   ```
   If any IDs overlap across splits, re-split strictly by original source video before training.

---

## Experiments (Ablation & Cross-Dataset Evaluation)

- **Initialization Ablations** (MIM-pretrained vs. from-scratch vs. ImageNet-pretrained ViT-B/16):
  ```bash
  python fine_tuning.py --init_mode mim --pretrained_path models/Spatial_Only_More_than_Base_PreTrained_4.pth
  python fine_tuning.py --init_mode scratch
  python fine_tuning.py --init_mode imagenet --unfreeze_layers 4
  ```
- **Cross-Dataset Evaluation** (e.g., Celeb-DF or FaceForensics++ organized as `FAKE/` and `REAL/`):
  ```bash
  python evaluate.py --model_path models/More_than_Base_Finetuned_15_Last_4_best.pt --data_dir data/celeb_df
  ```

---

## Limitations

- **Frame-level evaluation**: Predictions operate on individual face crops without temporal video aggregation.
- **Single-dataset scope**: Fine-tuned and evaluated on DFDC only; no cross-dataset generalization benchmark (e.g., Celeb-DF or FaceForensics++) has been run.
- **Face-cropped input assumed**: `infer.py` applies `Resize` + `CenterCrop` directly without running a face detector first, so uncropped full-scene images may degrade accuracy.
- **Not for forensic or legal use**: Intended for research and educational experimentation only; predictions and Grad-CAM heatmaps are not forensic proof.

---

## Checkpoint Management

Resume interrupted training runs without losing step progress or optimizer momentum:

```python
import checkpointing

# To save a complete checkpoint
checkpointing.save_checkpoint(
    model, optimizer, scaler,
    epoch=5,
    save_dir='checkpoints',
    filename='checkpoint_epoch_5.pth',
    loss=0.123,
    accuracy=0.95,
    step=12500
)

# To load with device mapping support
start_epoch, current_step, loss, model, optimizer, scaler = checkpointing.load_checkpoint(
    model, optimizer, scaler,
    checkpoint_path='checkpoints/checkpoint_epoch_5.pth',
    map_location='cuda'
)
```

---

## Running Tests

Install dev dependencies and run the unit test suite:

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Acknowledgments

- Vision Transformer based on [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al.)](https://arxiv.org/abs/2010.11929).
- Masked Autoencoder design inspired by [Masked Autoencoders Are Scalable Vision Learners (He et al.)](https://arxiv.org/abs/2111.06377).
- Deepfake Detection Challenge Dataset provided by [Kaggle & Meta AI](https://www.kaggle.com/c/deepfake-detection-challenge).
