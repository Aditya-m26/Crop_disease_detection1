import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.applications.vgg16 import preprocess_input

import config
from data_pipeline import load_class_names

MODEL_FILE = "vgg16_finetuned_best.keras"
UNSEEN = ["Rust", "Sudden Death Syndrome", "Target Leaf Spot"]
BATCH = 32

class_names = load_class_names()
images = np.load(config.CACHE_DIR / "images_224.npy")
meta = pd.read_csv(config.CACHE_DIR / "metadata.csv")
splits = pd.read_csv(config.REPORTS_DIR / "splits.csv")

sel = meta[meta["class_folder"].isin(UNSEEN)].copy()
assert not (set(sel["idx"]) & set(splits["idx"])), "unseen images overlap with train/val/test"
print(f"Unseen-disease images: {len(sel)}")
print(sel["class_folder"].value_counts().to_string(), "\n")

model = keras.models.load_model(config.MODELS_DIR / MODEL_FILE)

probs = []
for i in range(0, len(sel), BATCH):
    batch = images[sel["idx"].values[i:i + BATCH]].astype("float32")
    probs.append(model.predict(preprocess_input(batch), verbose=0))
probs = np.concatenate(probs)

sel["predicted_class"] = [class_names[i] for i in probs.argmax(axis=1)]
sel["score"] = probs.max(axis=1)

# ---------- Where do the unseen diseases go? ----------
table = pd.crosstab(sel["class_folder"], sel["predicted_class"]).reindex(
    columns=class_names, fill_value=0)
print("Predicted class for each unseen disease (rows = true disease, not in the model's labels):")
print(table.to_string())

# ---------- How confident is the model while being wrong? ----------
stats = sel.groupby("class_folder")["score"].agg(
    median_score="median",
    share_ge_70=lambda s: (s >= 0.70).mean(),
    share_ge_90=lambda s: (s >= 0.90).mean(),
)
print("\nModel score on these images:")
print(stats.round(3).to_string())
print(f"\nAll {len(sel)} images: {(sel['score'] >= 0.70).mean():.1%} scored >= 0.70, "
      f"{(sel['score'] >= 0.90).mean():.1%} scored >= 0.90")
print(f"Called 'Healthy Soybean Leaf': {int((sel['predicted_class'] == class_names[0]).sum())} of {len(sel)}")

sel[["class_folder", "file", "predicted_class", "score"]].to_csv(
    config.REPORTS_DIR / "unseen_probe.csv", index=False)

# ---------- Chart ----------
ax = table.plot(kind="bar", stacked=True, figsize=(9, 5.5), rot=15)
ax.set_xlabel("True disease (not among the model's 4 labels)")
ax.set_ylabel("Number of images")
ax.set_title("What the 4-class model predicts for diseases it has never seen")
ax.legend(title="Predicted as")
plt.tight_layout()
out = config.FIGURES_DIR / "unseen_probe.png"
plt.savefig(out, dpi=110)
print(f"\nSaved: {out}")
plt.show()