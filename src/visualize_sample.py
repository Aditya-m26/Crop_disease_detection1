import random
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import config

random.seed(config.SEED)
N_PER_CLASS = 4
PREVIEW_SIZE = (600, 600)

folders = [f for f in config.FOLDER_TO_LABEL if (config.RAW_DIR / f).is_dir()]

# ---------- 1. Count EXIF orientation tags (1 = normal, anything else = rotated/flipped) ----------
orientation_counter = Counter()
for folder_name in folders:
    for img_path in config.list_image_files(config.RAW_DIR / folder_name):
        with Image.open(img_path) as im:
            orientation_counter[im.getexif().get(0x0112, "no tag")] += 1
print("EXIF orientation tags (1 = normal):", dict(orientation_counter))

# ---------- 2. Sample grid ----------
fig, axes = plt.subplots(len(folders), N_PER_CLASS,
                         figsize=(3 * N_PER_CLASS, 3 * len(folders)))

for r, folder_name in enumerate(folders):
    files = config.list_image_files(config.RAW_DIR / folder_name)
    picks = random.sample(files, min(N_PER_CLASS, len(files)))
    for c in range(N_PER_CLASS):
        ax = axes[r][c]
        ax.axis("off")
        if c < len(picks):
            with Image.open(picks[c]) as im:
                im.draft("RGB", PREVIEW_SIZE)          # fast low-res decode for JPEGs
                im = ImageOps.exif_transpose(im)       # apply the rotation tag, if any
                im = im.convert("RGB")
                im.thumbnail(PREVIEW_SIZE)
                ax.imshow(im)
            if c == 0:
                ax.set_title(config.FOLDER_TO_LABEL[folder_name],
                             loc="left", fontsize=12, fontweight="bold", pad=6)

plt.subplots_adjust(hspace=0.35, top=0.95, bottom=0.02, left=0.02, right=0.98)
out_path = config.FIGURES_DIR / "sample_grid.png"
plt.savefig(out_path, dpi=110)
print(f"Saved: {out_path}")
plt.show()