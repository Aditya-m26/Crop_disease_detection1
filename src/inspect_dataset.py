from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

import config

if not config.RAW_DIR.exists():
    raise SystemExit(f"Dataset folder not found: {config.RAW_DIR}")

class_folders = sorted(p for p in config.RAW_DIR.iterdir() if p.is_dir())
print(f"Dataset location: {config.RAW_DIR}")
print(f"Class folders found: {len(class_folders)}\n")

rows = []
mode_counter = Counter()
widths, heights = [], []
size_counter = Counter()
unreadable = 0

for folder in class_folders:
    all_files = [p for p in folder.iterdir() if p.is_file()]
    images = config.list_image_files(folder)
    for img_path in images:
        try:
            with Image.open(img_path) as im:
                mode_counter[im.mode] += 1
                widths.append(im.size[0])
                heights.append(im.size[1])
                size_counter[im.size] += 1
        except Exception:
            unreadable += 1
    rows.append({
        "folder": folder.name,
        "display_label": config.FOLDER_TO_LABEL.get(folder.name, "(NOT IN MAPPING)"),
        "images": len(images),
        "non_image_files": len(all_files) - len(images),
        "selected": "yes" if folder.name in config.SELECTED_FOLDERS else "",
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))

total = df["images"].sum()
print(f"\nTotal images: {total}")
print(f"Smallest class: {df['images'].min()} | Largest class: {df['images'].max()}")
print(f"Imbalance ratio (largest/smallest): {df['images'].max() / df['images'].min():.2f}")

selected_total = df.loc[df["selected"] == "yes", "images"].sum()
print(f"Images in the 4 selected classes: {selected_total}")

print("\nColor modes:", dict(mode_counter))
print(f"Width  range: {min(widths)} - {max(widths)}")
print(f"Height range: {min(heights)} - {max(heights)}")
print(f"Distinct image sizes: {len(size_counter)}")
print("Most common sizes:", size_counter.most_common(3))
print(f"Images Pillow could not open: {unreadable}")

# Save report
csv_path = config.REPORTS_DIR / "class_counts.csv"
df.to_csv(csv_path, index=False)

# Bar chart
colors = ["tab:green" if s == "yes" else "tab:gray" for s in df["selected"]]
plt.figure(figsize=(9, 5))
plt.bar(df["display_label"], df["images"], color=colors)
plt.xticks(rotation=35, ha="right")
plt.ylabel("Number of images")
plt.title("Images per class (green = selected for training)")
plt.tight_layout()
fig_path = config.FIGURES_DIR / "class_distribution.png"
plt.savefig(fig_path, dpi=120)
print(f"\nSaved: {csv_path}\nSaved: {fig_path}")
plt.show()