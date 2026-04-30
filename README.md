# Vehicle Image Classifier

A deep learning image classification system that identifies 10 popular vehicle models from photos using transfer learning with EfficientNetB3. Built as a complete end-to-end ML pipeline — from dataset collection to a desktop GUI inference app.

![Training History](training_history.png)

## Features

- **4-script ML pipeline** — scrape → clean → train → classify, each step standalone and rerunnable
- **91.3% validation accuracy** across 10 vehicle classes via EfficientNetB3 transfer learning
- **Desktop GUI app** — Tkinter-based interface with image preview, confidence bar, and top-5 predictions
- **Dual-mode inference** — automatically uses your custom model if available, falls back to generic ImageNet (MobileNetV2)
- **Smart dataset cleaning** — removes corrupt files, tiny images, near-duplicates (perceptual hashing), and grayscale sketches
- **Two-phase training** — frozen feature extraction followed by fine-tuning of upper layers for maximum accuracy

## Supported Vehicle Classes

| # | Vehicle |
|---|---------|
| 1 | Chevrolet Corvette |
| 2 | Chevrolet Silverado |
| 3 | Ford F-150 |
| 4 | Ford Mustang |
| 5 | Honda CR-V |
| 6 | Honda Civic |
| 7 | Jeep Wrangler |
| 8 | Tesla Model 3 |
| 9 | Toyota Camry |
| 10 | Toyota RAV4 |

## Tech Stack

- **Python 3.12**
- **TensorFlow / Keras** — EfficientNetB3 transfer learning, data augmentation, two-phase training
- **OpenCV** — image loading and preprocessing for inference
- **Pillow** — image manipulation and GUI preview rendering
- **Tkinter** — desktop GUI framework
- **Matplotlib** — training history visualization
- **scikit-learn** — dataset splitting utilities
- **bing-image-downloader** — automated training image collection

## Project Structure
vehicle-image-classifier/
├── download_images.py          # Step 1: Scrape training images from Bing
├── clean_dataset.py            # Step 2: Remove bad/duplicate/tiny images
├── train_model.py              # Step 3: Train EfficientNetB3 model
├── vehicle_classifier_app.py   # Step 4: Desktop GUI for inference
├── class_names.txt             # Class labels in training order
├── training_history.png        # Accuracy & loss curves
├── requirements.txt            # Python dependencies
└── README.md

## Installation

### Prerequisites

- Python 3.10+ (developed on 3.12)
- NVIDIA GPU + CUDA (optional but recommended for training — developed on RTX 2070 Super via WSL2/Ubuntu)

### Setup

```bash
git clone https://github.com/yourusername/vehicle-image-classifier.git
cd vehicle-image-classifier
pip install -r requirements.txt
```

## Usage

### Full Pipeline (train your own model)

**Step 1 — Download training images:**

```bash
python download_images.py
```

Scrapes ~1,200 images per vehicle class from Bing using decade-specific and angle-specific queries for maximum variety. Images are saved to `dataset/<Vehicle Name>/`.

**Step 2 — Clean the dataset:**

```bash
python clean_dataset.py
```

Removes corrupt files, images under 100×100px, near-duplicates via perceptual hashing, non-standard formats (converts WEBP → JPEG), and pure grayscale sketches.

**Step 3 — Train the model:**

```bash
python train_model.py
```

Runs two-phase transfer learning:
1. **Phase 1** (25 epochs) — trains only the custom classification head with the EfficientNetB3 backbone frozen
2. **Phase 2** (20 epochs) — unfreezes the top layers of the backbone and fine-tunes end-to-end at a lower learning rate

Outputs `vehicle_model.keras`, `class_names.txt`, and `training_history.png`.

**Step 4 — Run the classifier app:**

```bash
python vehicle_classifier_app.py
```

### Inference Only (skip training)

If you just want to run the GUI without training, the app falls back to a generic ImageNet model (MobileNetV2). You won't get make/model predictions, but it will still identify general vehicle types.

To use the custom model, place `vehicle_model.keras` and `class_names.txt` in the same directory as the app.

## How It Works

### Training Approach

The model uses **EfficientNetB3** pretrained on ImageNet as a feature extractor, with a custom classification head:
EfficientNetB3 (frozen) → GlobalAveragePooling2D → Dense(512) → Dropout(0.4) → Dense(256) → Dropout(0.3) → Dense(10, softmax)
Data augmentation includes random horizontal flips, rotation (±15°), zoom (±20%), brightness, and contrast adjustments.

### Key Iterations

The model went through several iterations to reach 91.3% accuracy:
- **v1** (~53%) — small dataset, basic architecture
- **v2–v3** — scaled up image collection, added dataset cleaning pipeline
- **v4** — upgraded from EfficientNetB0 to B3, fixed a critical `initial_epoch` bug in the fine-tuning phase that was resetting training progress

### GUI Application

The desktop app features a dark-themed UI with file browser, image preview panel, top-5 predictions with confidence bar, automatic model detection (custom vs. generic badge), vehicle-type emoji icons, and threaded model loading/inference to keep the UI responsive.

## Training Results

| Metric | Value |
|--------|-------|
| Best Validation Accuracy | 91.3% |
| Architecture | EfficientNetB3 |
| Input Resolution | 300×300 |
| Total Epochs | ~45 (25 frozen + 20 fine-tuned) |
| Training Hardware | NVIDIA RTX 2070 Super (WSL2/Ubuntu + CUDA) |

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
