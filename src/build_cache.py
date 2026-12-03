import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from image_utils import load_for_model

rows, arrays = [], []

for folder_name, label in config.FOLDER_TO_LABEL.items():
    folder = config.RAW_DIR / folder_name
    if not folder.is_dir():
        print(f"Skipping missing folder: {folder_name}")
        continue
    for path in tqdm(config.list_image_files(folder), desc=f"{folder_name:22s}"):
        arrays.append(load_for_model(path))
        rows.append({"class_folder": folder_name, "display_label": label, "file": path.name})

images = np.stack(arrays)                        # (N, 224, 224, 3), uint8
meta = pd.DataFrame(rows)
meta.insert(0, "idx", np.arange(len(meta)))

np.save(config.CACHE_DIR / "images_224.npy", images)
meta.to_csv(config.CACHE_DIR / "metadata.csv", index=False)

print("\nCached images:", images.shape, images.dtype)
print(f"Pixel value range: {images.min()} to {images.max()}")
print(f"Array size in memory: {images.nbytes / 1e6:.0f} MB")
print("\nImages per class folder:")
print(meta["class_folder"].value_counts().sort_index().to_string())
print(f"\nSaved to: {config.CACHE_DIR}")

# ---------- Preview: what the model will actually see ----------
random.seed(config.SEED)
picks = random.sample(range(len(meta)), 12)
fig, axes = plt.subplots(3, 4, figsize=(12, 10))
for ax, i in zip(axes.flat, picks):
    ax.imshow(images[i])
    ax.set_title(f"{meta.loc[i, 'display_label']}\n{meta.loc[i, 'file']}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
out = config.FIGURES_DIR / "cache_preview.png"
plt.savefig(out, dpi=100)
print(f"Saved: {out}")
plt.show()