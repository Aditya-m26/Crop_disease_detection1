import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_pipeline import load_class_names, load_splits, make_dataset

MAX_EPOCHS = 15
PATIENCE = 5
LEARNING_RATE = 1e-5          # very small, so pretrained weights change only gently

keras.utils.set_random_seed(config.SEED)

class_names = load_class_names()
data = load_splits()
train_ds = make_dataset(*data["train"], training=True)
val_ds = make_dataset(*data["val"], training=False)

# ---------- 1. Load the best frozen model and unfreeze block5 only ----------
model = keras.models.load_model(config.MODELS_DIR / "vgg16_frozen_best.keras")
base = model.get_layer("vgg16")
base.trainable = True
for layer in base.layers:
    layer.trainable = layer.name.startswith("block5")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
frozen = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
print(f"Trainable parameters: {trainable:,} | frozen: {frozen:,}")
print("Unfrozen layers:", [l.name for l in base.layers if l.trainable])

# ---------- 2. Starting point (must match the frozen model) ----------
start_loss, start_acc = model.evaluate(val_ds, verbose=0)
print(f"\nStarting point on validation: loss={start_loss:.4f}, accuracy={start_acc:.4f}")

# ---------- 3. Train ----------
best_path = config.MODELS_DIR / "vgg16_finetuned_best.keras"
if best_path.exists():
    best_path.unlink()          # avoid mixing up with an older run

callbacks = [
    # only saves if validation loss beats the frozen model's loss
    keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss", save_best_only=True,
                                    initial_value_threshold=start_loss, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                  restore_best_weights=True, verbose=1),
    keras.callbacks.CSVLogger(str(config.REPORTS_DIR / "history_finetune.csv")),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
                    callbacks=callbacks, verbose=2)

# ---------- 4. Summary ----------
hist = pd.DataFrame(history.history)
hist.insert(0, "epoch", range(1, len(hist) + 1))
best = int(hist["val_loss"].idxmin())
print(f"\nEpochs run: {len(hist)} | best epoch: {best + 1}")
print(hist.loc[best, ["loss", "accuracy", "val_loss", "val_accuracy"]].round(4).to_string())
print(f"\nFROZEN model      : val_loss={start_loss:.4f}, val_accuracy={start_acc:.4f}")
print(f"FINE-TUNED (best) : val_loss={hist.loc[best, 'val_loss']:.4f}, "
      f"val_accuracy={hist.loc[best, 'val_accuracy']:.4f}")
print(f"Fine-tuned model file saved (it beat the frozen val_loss): {best_path.exists()}")

# ---------- 5. Graphs ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (tc, vc, title) in zip(axes, [("accuracy", "val_accuracy", "Accuracy"),
                                      ("loss", "val_loss", "Loss")]):
    ax.plot(hist["epoch"], hist[tc], marker="o", label="train")
    ax.plot(hist["epoch"], hist[vc], marker="o", label="validation")
    ax.axhline(start_acc if tc == "accuracy" else start_loss, color="gray",
               linestyle=":", label="frozen model (val)")
    ax.axvline(best + 1, color="gray", linestyle="--", label="best epoch")
    ax.set_xlabel("Epoch")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
out = config.FIGURES_DIR / "training_curves_finetune.png"
plt.savefig(out, dpi=110)
print(f"Saved: {out}")
plt.show()