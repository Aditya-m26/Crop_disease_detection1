import hashlib

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import config
from image_utils import open_rgb_upright

HASH_PREVIEW = 256          # decode size used for hashing
NEAR_DUP_THRESHOLD = 12      # max differing bits (of 64) to flag a near-duplicate candidate
MAX_PAIRS_SHOWN = 14

# 8 flips/rotations, so rotated or mirrored copies are also caught
TRANSFORMS = [
    None,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
]


def md5_of_file(path, chunk_size=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            h.update(block)
    return h.hexdigest()


def hash_bits(im):
    return np.array(imagehash.phash(im).hash, dtype=np.float32).flatten()   # 64 values of 0/1


# ---------- 1. Collect all image files (all 7 classes) ----------
all_files = []
for folder_name in config.FOLDER_TO_LABEL:
    folder = config.RAW_DIR / folder_name
    if folder.is_dir():
        all_files += [(folder_name, p) for p in config.list_image_files(folder)]

# ---------- 2. Corrupted-image check + fingerprints ----------
records = []
hash_variants = []     # one (8, 64) array per readable image, same order as "ok" rows

for folder_name, path in tqdm(all_files, desc="Checking images"):
    rec = {"class_folder": folder_name, "file": path.name,
           "status": "ok", "error": "", "md5": ""}
    try:
        with Image.open(path) as im:
            im.verify()                                    # quick structural check
        im = open_rgb_upright(path, preview_max=HASH_PREVIEW)   # forces a real decode
        rec["md5"] = md5_of_file(path)
        variants = [hash_bits(im if t is None else im.transpose(t)) for t in TRANSFORMS]
        hash_variants.append(np.stack(variants))
    except Exception as e:
        rec["status"] = "CORRUPTED"
        rec["error"] = f"{type(e).__name__}: {e}"
    records.append(rec)

df = pd.DataFrame(records)
df.to_csv(config.REPORTS_DIR / "data_quality.csv", index=False)

bad = df[df["status"] != "ok"]
ok = df[df["status"] == "ok"].reset_index(drop=True)
N = len(ok)

print(f"\nImages checked : {len(df)}")
print(f"Corrupted      : {len(bad)}")
if len(bad):
    print(bad[["class_folder", "file", "error"]].to_string(index=False))

# ---------- 3. Exact duplicates (identical file bytes) ----------
exact = ok[ok.duplicated("md5", keep=False)]
print(f"\nImages that have a byte-identical twin: {len(exact)} "
      f"(in {exact['md5'].nunique()} groups)")

# ---------- 4. Near-duplicates (perceptual hash, min over 8 flips/rotations) ----------
hv = np.stack(hash_variants)            # (N, 8, 64)
base = hv[:, 0, :]                      # (N, 64) unmodified hashes
dist = np.full((N, N), 64.0, dtype=np.float32)
for k in range(len(TRANSFORMS)):
    var = hv[:, k, :]
    # Hamming distance between 0/1 vectors = sum(a) + sum(b) - 2 * dot(a, b)
    d = base.sum(1)[:, None] + var.sum(1)[None, :] - 2.0 * (base @ var.T)
    dist = np.minimum(dist, d)

iu, ju = np.triu_indices(N, k=1)        # each pair once
pair_dist = dist[iu, ju]

print("\nPairs of images with hash distance <= t (out of 64 bits):")
for t in (0, 2, 4, 6, 8, 10, 12):
    print(f"  t <= {t:2d}: {int((pair_dist <= t).sum())}")

sel = pair_dist <= NEAR_DUP_THRESHOLD
pairs = pd.DataFrame({
    "class_a": ok["class_folder"].values[iu[sel]],
    "file_a": ok["file"].values[iu[sel]],
    "class_b": ok["class_folder"].values[ju[sel]],
    "file_b": ok["file"].values[ju[sel]],
    "hash_distance": pair_dist[sel].astype(int),
    "same_md5": ok["md5"].values[iu[sel]] == ok["md5"].values[ju[sel]],
})
pairs["cross_class"] = pairs["class_a"] != pairs["class_b"]
pairs = pairs.sort_values(["hash_distance", "cross_class"],
                          ascending=[True, False]).reset_index(drop=True)
pairs.to_csv(config.REPORTS_DIR / "duplicate_pairs.csv", index=False)

print(f"\nFlagged pairs at threshold {NEAR_DUP_THRESHOLD}: {len(pairs)}")
print(f"  of which across DIFFERENT classes: {int(pairs['cross_class'].sum())}")
if len(pairs):
    print(pairs.head(15).to_string(index=False))

# ---------- 5. Visual review sheet ----------
if len(pairs):
    show = pairs.head(MAX_PAIRS_SHOWN)
    fig, axes = plt.subplots(len(show), 2, figsize=(7, 3.2 * len(show)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(show.itertuples()):
        for c, (cls, fname) in enumerate([(row.class_a, row.file_a),
                                          (row.class_b, row.file_b)]):
            ax = axes[r][c]
            ax.axis("off")
            ax.imshow(open_rgb_upright(config.RAW_DIR / cls / fname, preview_max=400))
            prefix = f"distance={row.hash_distance} | " if c == 0 else ""
            ax.set_title(f"{prefix}{cls}\n{fname}", fontsize=8)
    plt.tight_layout()
    out = config.FIGURES_DIR / "duplicate_pairs.png"
    plt.savefig(out, dpi=110)
    print(f"\nSaved: {out}")
    plt.show()

print("\nReports saved in:", config.REPORTS_DIR)