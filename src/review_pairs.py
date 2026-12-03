import matplotlib.pyplot as plt
import pandas as pd

import config
from image_utils import open_rgb_upright

CROSS_CLASS = True    # False = the 4 same-class pairs, True = the 10 cross-class pairs

pairs = pd.read_csv(config.REPORTS_DIR / "duplicate_pairs.csv")
subset = pairs[pairs["cross_class"] == CROSS_CLASS].reset_index(drop=True)
n = len(subset)
rows = (n + 1) // 2

fig, axes = plt.subplots(rows, 4, figsize=(16, 4.4 * rows), squeeze=False)
for ax in axes.flat:
    ax.axis("off")

for i, row in enumerate(subset.itertuples()):
    r, c = divmod(i, 2)
    for k, (cls, fname) in enumerate([(row.class_a, row.file_a),
                                      (row.class_b, row.file_b)]):
        ax = axes[r][c * 2 + k]
        ax.imshow(open_rgb_upright(config.RAW_DIR / cls / fname, preview_max=700))
        ax.set_title(f"{cls}\n{fname}", fontsize=10)

plt.tight_layout()
name = "review_cross_class.png" if CROSS_CLASS else "review_same_class.png"
out = config.FIGURES_DIR / name
plt.savefig(out, dpi=100)
print(f"{n} pairs shown. Saved: {out}")
plt.show()