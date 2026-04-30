"""
Vehicle Model Trainer — Transfer Learning with EfficientNetB3
--------------------------------------------------------------
Fine-tunes EfficientNetB3 on your custom vehicle dataset.
Stronger feature extraction than B0, well within 2070 Super's capacity.

Requirements (WSL2):
    pip install tensorflow[and-cuda] numpy Pillow matplotlib scikit-learn

Run:
    python3 train_model.py

Output:
    vehicle_model.keras      — your trained model
    class_names.txt          — list of classes in training order
    training_history.png     — accuracy/loss chart
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR   = os.path.join(PROJECT_DIR, "dataset")
MODEL_OUT     = os.path.join(PROJECT_DIR, "vehicle_model.keras")
CLASSES_OUT   = os.path.join(PROJECT_DIR, "class_names.txt")
HISTORY_OUT   = os.path.join(PROJECT_DIR, "training_history.png")

IMG_SIZE      = (300, 300)      # EfficientNetB3 optimal input size
BATCH_SIZE    = 32              # B3 uses more VRAM, so 32 is safer
EPOCHS_FROZEN = 25
EPOCHS_TUNED  = 20
LR_PHASE1     = 1e-4
LR_PHASE2     = 3e-5
UNFREEZE_FROM = 150             # B3 has more layers, unfreeze deeper
VAL_SPLIT     = 0.2
MIN_IMAGES    = 30

# ─────────────────────────────────────────────────────────────────────────────

def check_gpu():
    """Report available devices."""
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  GPU detected: {gpus[0].name}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("  No GPU found — training on CPU (slower)")
    return len(gpus) > 0


def check_dataset(dataset_dir: str):
    """Validate dataset folder and report class sizes."""
    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(
            f"Dataset folder '{dataset_dir}' not found.\n"
            "Run download_images.py first."
        )

    classes = []
    skipped = []
    for cls in sorted(os.listdir(dataset_dir)):
        cls_path = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ]
        if len(images) >= MIN_IMAGES:
            classes.append((cls, len(images)))
        else:
            skipped.append((cls, len(images)))

    if len(classes) < 2:
        raise ValueError(
            f"Need at least 2 classes with {MIN_IMAGES}+ images each.\n"
            f"Currently have: {classes}"
        )

    print("\n" + "=" * 60)
    print("  Dataset summary")
    print("=" * 60)
    for cls, count in classes:
        bar = "█" * min(count // 10, 30)
        print(f"  {cls:<35} {count:>4} images  {bar}")
    if skipped:
        print(f"\n  Skipped (too few images): {[c for c, _ in skipped]}")
    print(f"\n  Classes to train: {len(classes)}")
    print(f"  Total images:     {sum(c for _, c in classes)}")
    print("=" * 60)

    return [cls for cls, _ in classes]


def build_data_pipeline(dataset_dir: str, class_names: list):
    """Build train/validation datasets with augmentation."""
    import tensorflow as tf

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VAL_SPLIT,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_names=class_names,
        label_mode="categorical",
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VAL_SPLIT,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_names=class_names,
        label_mode="categorical",
    )

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomBrightness(0.15),
        tf.keras.layers.RandomContrast(0.15),
    ], name="augmentation")

    preprocess = tf.keras.layers.Lambda(
        lambda x: tf.keras.applications.efficientnet.preprocess_input(x),
        name="preprocess"
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (train_ds
                .map(lambda x, y: (augment(x, training=True), y),
                     num_parallel_calls=AUTOTUNE)
                .map(lambda x, y: (preprocess(x), y),
                     num_parallel_calls=AUTOTUNE)
                .prefetch(AUTOTUNE))

    val_ds = (val_ds
              .map(lambda x, y: (preprocess(x), y),
                   num_parallel_calls=AUTOTUNE)
              .prefetch(AUTOTUNE))

    return train_ds, val_ds


def build_model(num_classes: int):
    """Build transfer learning model on top of EfficientNetB3."""
    import tensorflow as tf

    base = tf.keras.applications.EfficientNetB3(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs  = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x       = base(inputs, training=False)
    x       = tf.keras.layers.GlobalAveragePooling2D()(x)
    x       = tf.keras.layers.Dense(512, activation="relu")(x)
    x       = tf.keras.layers.Dropout(0.4)(x)
    x       = tf.keras.layers.Dense(256, activation="relu")(x)
    x       = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base


def train():
    import tensorflow as tf

    print("\n[0/5] Checking hardware...")
    has_gpu = check_gpu()

    print("\n[1/5] Checking dataset...")
    class_names = check_dataset(DATASET_DIR)
    num_classes = len(class_names)

    with open(CLASSES_OUT, "w") as f:
        f.write("\n".join(class_names))
    print(f"\n  Class names saved → {CLASSES_OUT}")

    print("\n[2/5] Building data pipeline...")
    train_ds, val_ds = build_data_pipeline(DATASET_DIR, class_names)

    print("\n[3/5] Building model (EfficientNetB3 + custom head)...")
    model, base = build_model(num_classes)
    model.summary(line_length=70)

    # ── Phase 1: Train the new head only ─────────────────────────────────────
    print(f"\n[4/5] Phase 1 — training new head ({EPOCHS_FROZEN} epochs)...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_PHASE1),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_phase1 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, verbose=1),
    ]

    history1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS_FROZEN, callbacks=callbacks_phase1,
    )

    phase1_epochs = len(history1.history["accuracy"])
    print(f"\n  Phase 1 completed {phase1_epochs} epochs")

    # ── Phase 2: Unfreeze top layers and fine-tune ────────────────────────────
    print(f"\n[5/5] Phase 2 — fine-tuning top layers ({EPOCHS_TUNED} epochs)...")
    base.trainable = True
    for layer in base.layers[:UNFREEZE_FROM]:
        layer.trainable = False

    # Count how many layers are now trainable
    trainable_count = sum(1 for l in base.layers if l.trainable)
    print(f"  Unfroze {trainable_count} of {len(base.layers)} base layers")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR_PHASE2),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_phase2 = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=3, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_OUT, monitor="val_accuracy",
            save_best_only=True, verbose=1),
    ]

    # FIX: epochs must be initial_epoch + EPOCHS_TUNED, not just EPOCHS_TUNED
    history2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=phase1_epochs + EPOCHS_TUNED,
        initial_epoch=phase1_epochs,
        callbacks=callbacks_phase2,
    )

    # ── Save final model ──────────────────────────────────────────────────────
    model.save(MODEL_OUT)
    print(f"\n  Model saved → {MODEL_OUT}")

    # ── Plot training history ─────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        acc  = history1.history.get("accuracy", [])  + history2.history.get("accuracy", [])
        val  = history1.history.get("val_accuracy", []) + history2.history.get("val_accuracy", [])
        loss = history1.history.get("loss", []) + history2.history.get("loss", [])
        vloss= history1.history.get("val_loss", []) + history2.history.get("val_loss", [])

        if acc:
            epochs_range = range(1, len(acc) + 1)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            fig.patch.set_facecolor("#0f1117")
            for ax in (ax1, ax2):
                ax.set_facecolor("#1a1d27")
                ax.tick_params(colors="#6b7280")
                ax.xaxis.label.set_color("#6b7280")
                ax.yaxis.label.set_color("#6b7280")
                ax.title.set_color("#e8eaf0")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#2a2d3a")

            ax1.plot(epochs_range, acc,  color="#4f8ef7", label="Train accuracy")
            ax1.plot(epochs_range, val,  color="#10b981", label="Val accuracy", linestyle="--")
            if phase1_epochs > 0:
                ax1.axvline(x=phase1_epochs,
                            color="#f59e0b", linestyle=":", alpha=0.7, label="Fine-tune start")
            ax1.set_title("Accuracy"); ax1.set_xlabel("Epoch"); ax1.legend()

            ax2.plot(epochs_range, loss,  color="#4f8ef7", label="Train loss")
            ax2.plot(epochs_range, vloss, color="#10b981", label="Val loss", linestyle="--")
            if phase1_epochs > 0:
                ax2.axvline(x=phase1_epochs,
                            color="#f59e0b", linestyle=":", alpha=0.7, label="Fine-tune start")
            ax2.set_title("Loss"); ax2.set_xlabel("Epoch"); ax2.legend()

            plt.tight_layout()
            plt.savefig(HISTORY_OUT, dpi=120, facecolor=fig.get_facecolor())
            print(f"  Training chart saved → {HISTORY_OUT}")
        else:
            print("  (No training history to plot)")

    except ImportError:
        print("  (Install matplotlib to see training chart)")

    # ── Final report ──────────────────────────────────────────────────────────
    all_val_acc = history1.history.get("val_accuracy", []) + history2.history.get("val_accuracy", [])
    final_val_acc = max(all_val_acc) if all_val_acc else 0.0
    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Best validation accuracy: {final_val_acc * 100:.1f}%")
    print(f"  Classes trained:          {num_classes}")
    print(f"  Model file:               {MODEL_OUT}")
    print(f"  Class names file:         {CLASSES_OUT}")
    print("=" * 60)


if __name__ == "__main__":
    train()
