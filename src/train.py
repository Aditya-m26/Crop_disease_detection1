import keras
import matplotlib.pyplot as plt
import pandas as pd

import config
from build_model import build_model
from data_pipeline import load_class_names, load_splits, make_dataset

MAX_EPOCHS = 30
PATIENCE = 6          # stop if val_loss has not improved for this many epochs

keras.utils.set_random_seed(config.SEED)

class_names = load_class_names()
data = load_splits()
train_ds = make_dataset(*data["train"], training=True)
val_ds = make_dataset(*data["val"], training=False)

model, base = build_model(num_classes=len(class_names))

best_path = config.MODELS_DIR / "vgg16_frozen_best.keras"
callbacks = [
    keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss",
                                    save_best_only=True, verbose=1),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                  restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                      min_lr=1e-5, verbose=1),
    keras.callbacks.CSVLogger(str(config.REPORTS_DIR / "history_frozen.csv")),
]

history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
                    callbacks=callbacks, verbose=2)

# ---------- Summary ----------
hist = pd.DataFrame(history.history)
hist.insert(0, "epoch", range(1, len(hist) + 1))
best = int(hist["val_loss"].idxmin())
print(f"\nEpochs run: {len(hist)}")
print(f"Best epoch (lowest val_loss): {best + 1}")
print(hist.loc[best, ["loss", "accuracy", "val_loss", "val_accuracy"]].round(4).to_string())
print(f"\nBest model saved to: {best_path}")

# ---------- Training graphs ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (train_col, val_col, title) in zip(
        axes, [("accuracy", "val_accuracy", "Accuracy"), ("loss", "val_loss", "Loss")]):
    ax.plot(hist["epoch"], hist[train_col], marker="o", label="train")
    ax.plot(hist["epoch"], hist[val_col], marker="o", label="validation")
    ax.axvline(best + 1, color="gray", linestyle="--", label="best epoch")
    ax.set_xlabel("Epoch")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
out = config.FIGURES_DIR / "training_curves_frozen.png"
plt.savefig(out, dpi=110)
print(f"Saved: {out}")
plt.show()