import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import config
from data_pipeline import load_class_names, load_splits, make_dataset

SPLIT = "test"                         # "test" only ONCE, at the very end                        # "test" only ONCE, at the very end
MODEL_FILE = "vgg16_finetuned_best.keras"
TAG = "finetuned"                         # used in output file names

if SPLIT == "test":
    if input("This uses the final TEST set. Type YES to continue: ") != "YES":
        raise SystemExit("Cancelled.")

class_names = load_class_names()
data = load_splits()
X, y = data[SPLIT]
ds = make_dataset(X, y, training=False)         # no shuffling, no augmentation

# file names in the same order as X and y
splits_df = pd.read_csv(config.REPORTS_DIR / "splits.csv")
files = splits_df[splits_df["split"] == SPLIT]["file"].values
assert len(files) == len(y)

model = keras.models.load_model(config.MODELS_DIR / MODEL_FILE)
probs = model.predict(ds, verbose=0)
pred = probs.argmax(axis=1)
conf = probs.max(axis=1)

# ---------- 1. Accuracy and per-class metrics ----------
acc = accuracy_score(y, pred)
print(f"Split: {SPLIT} | images: {len(y)} | accuracy: {acc:.4f} ({int((pred == y).sum())}/{len(y)} correct)\n")

labels = list(range(len(class_names)))
print(classification_report(y, pred, labels=labels, target_names=class_names,
                            digits=3, zero_division=0))
report = classification_report(y, pred, labels=labels, target_names=class_names,
                               output_dict=True, zero_division=0)
pd.DataFrame(report).T.to_csv(config.REPORTS_DIR / f"classification_report_{TAG}_{SPLIT}.csv")

# ---------- 2. Confusion matrix ----------
cm = confusion_matrix(y, pred, labels=labels)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"Confusion matrix ({TAG}, {SPLIT} set, n={len(y)})")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
cm_path = config.FIGURES_DIR / f"confusion_matrix_{TAG}_{SPLIT}.png"
plt.savefig(cm_path, dpi=110)
print(f"Saved: {cm_path}")

# ---------- 3. Error analysis ----------
wrong = np.where(pred != y)[0]
print(f"\nMisclassified images: {len(wrong)}")
print(f"Mean confidence on correct predictions: {conf[pred == y].mean():.3f}")
if len(wrong):
    print(f"Mean confidence on wrong predictions  : {conf[wrong].mean():.3f}")

errors = pd.DataFrame({
    "file": files[wrong],
    "true_class": [class_names[i] for i in y[wrong]],
    "predicted_class": [class_names[i] for i in pred[wrong]],
    "confidence": conf[wrong].round(3),
})
print(errors.to_string(index=False))
errors.to_csv(config.REPORTS_DIR / f"errors_{TAG}_{SPLIT}.csv", index=False)

if len(wrong):
    cols = min(4, len(wrong))
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(X[i])
        ax.set_title(f"{files[i]}\ntrue: {class_names[y[i]]}\npred: {class_names[pred[i]]} ({conf[i]:.2f})",
                     fontsize=9)
    plt.tight_layout()
    err_path = config.FIGURES_DIR / f"errors_{TAG}_{SPLIT}.png"
    plt.savefig(err_path, dpi=110)
    print(f"Saved: {err_path}")

plt.show()