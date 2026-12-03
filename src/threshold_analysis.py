import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.applications.vgg16 import preprocess_input

import config
from data_pipeline import load_splits, make_dataset

MODEL_FILE = "vgg16_finetuned_best.keras"
UNSEEN = ["Rust", "Sudden Death Syndrome", "Target Leaf Spot"]
THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999]
BATCH = 32

model = keras.models.load_model(config.MODELS_DIR / MODEL_FILE)

# ---------- In-scope images: validation set ----------
X_val, y_val = load_splits()["val"]
val_probs = model.predict(make_dataset(X_val, y_val, training=False), verbose=0)
val_score = val_probs.max(axis=1)
val_correct = val_probs.argmax(axis=1) == y_val
n_ok, n_bad = int(val_correct.sum()), int((~val_correct).sum())

# ---------- Out-of-scope images: unseen diseases ----------
images = np.load(config.CACHE_DIR / "images_224.npy")
meta = pd.read_csv(config.CACHE_DIR / "metadata.csv")
idxs = meta.loc[meta["class_folder"].isin(UNSEEN), "idx"].values
chunks = []
for i in range(0, len(idxs), BATCH):
    batch = images[idxs[i:i + BATCH]].astype("float32")
    chunks.append(model.predict(preprocess_input(batch), verbose=0))
unseen_score = np.concatenate(chunks).max(axis=1)
n_unseen = len(unseen_score)

# ---------- Table: what would a warning below each threshold do? ----------
rows = []
for t in THRESHOLDS:
    ok_flag = int((val_score[val_correct] < t).sum())
    bad_flag = int((val_score[~val_correct] < t).sum())
    un_flag = int((unseen_score < t).sum())
    rows.append({
        "threshold": t,
        f"correct val flagged (of {n_ok})": f"{ok_flag} ({ok_flag / n_ok:.0%})",
        f"wrong val flagged (of {n_bad})": f"{bad_flag}",
        f"unseen flagged (of {n_unseen})": f"{un_flag} ({un_flag / n_unseen:.0%})",
        "_ok": ok_flag / n_ok,
        "_unseen": un_flag / n_unseen,
    })
table = pd.DataFrame(rows)
print(table.drop(columns=["_ok", "_unseen"]).to_string(index=False))
print("\nNote: the validation set has only", n_bad, "wrong answers, so the 'wrong val flagged' column is almost anecdotal.")
table.drop(columns=["_ok", "_unseen"]).to_csv(config.REPORTS_DIR / "threshold_analysis.csv", index=False)

# ---------- Chart ----------
plt.figure(figsize=(8.5, 5.2))
plt.plot(THRESHOLDS, table["_ok"] * 100, marker="o", label="Correct in-scope answers flagged (cost)")
plt.plot(THRESHOLDS, table["_unseen"] * 100, marker="o", label="Unseen diseases flagged (benefit)")
plt.xlabel("Warning threshold (flag when model score is below this)")
plt.ylabel("% of images flagged")
plt.title("Cost and benefit of a confidence warning")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
out = config.FIGURES_DIR / "threshold_analysis.png"
plt.savefig(out, dpi=110)
print(f"Saved: {out}")
plt.show()