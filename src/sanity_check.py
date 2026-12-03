import keras
import matplotlib.pyplot as plt
import numpy as np
from keras.applications.vgg16 import preprocess_input

import config
from build_model import build_model
from data_pipeline import augmentation, load_class_names, load_splits, make_dataset

keras.utils.set_random_seed(config.SEED)

class_names = load_class_names()
data = load_splits()

# ---------- 1. Split shapes and label counts ----------
print("Split sizes and label counts (labels 0..3):")
for name, (X, y) in data.items():
    print(f"  {name:5s} X={X.shape} {X.dtype}  y={y.shape}  counts={np.bincount(y).tolist()}")

# ---------- 2. One training batch ----------
train_ds = make_dataset(*data["train"], training=True)
val_ds = make_dataset(*data["val"], training=False)

xb, yb = next(iter(train_ds))
xb = xb.numpy()
print(f"\nOne training batch: x={xb.shape} {xb.dtype}, y={tuple(yb.shape)}")
print(f"  value range after preprocess_input: {xb.min():.1f} to {xb.max():.1f}")

# ---------- 3. Validation must NOT be augmented ----------
xv, _ = next(iter(val_ds))
expected = preprocess_input(data["val"][0][:len(xv)].astype("float32"))
print("Validation batch identical to plain preprocessing (no augmentation):",
      bool(np.allclose(xv.numpy(), expected)))

# ---------- 4. Augmentation preview ----------
img = data["train"][0][0].astype("float32")
label = class_names[data["train"][1][0]]
fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
for i, ax in enumerate(axes.flat):
    ax.axis("off")
    if i == 0:
        ax.imshow(img.astype("uint8"))
        ax.set_title(f"ORIGINAL\n{label}", fontsize=10)
    else:
        aug = np.asarray(augmentation(img[None, ...], training=True))[0]
        ax.imshow(np.clip(aug, 0, 255).astype("uint8"))
        ax.set_title(f"augmented {i}", fontsize=10)
plt.tight_layout()
out = config.FIGURES_DIR / "augmentation_preview.png"
plt.savefig(out, dpi=100)
print(f"\nSaved: {out}")

# ---------- 5. Model ----------
model, base = build_model(num_classes=len(class_names))
model.summary()

trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
frozen = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
print(f"\nTrainable parameters    : {trainable:,}")
print(f"Non-trainable (frozen)  : {frozen:,}")
print(f"Output neurons          : {model.output_shape[-1]}  (classes: {len(class_names)})")

# ---------- 6. Untrained model on validation data ----------
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"\nUntrained model on validation: loss={loss:.3f}, accuracy={acc:.3f}")
print(f"(chance level: loss about {np.log(len(class_names)):.3f}, accuracy about {1 / len(class_names):.2f})")

plt.show()