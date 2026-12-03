from pathlib import Path

# ---------- Paths (relative to the project root) ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
MODELS_DIR = OUTPUT_DIR / "models"
CACHE_DIR = OUTPUT_DIR / "cache"

for _d in (FIGURES_DIR, REPORTS_DIR, MODELS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- Reproducibility ----------
SEED = 42

# ---------- Image settings ----------
IMG_SIZE = (224, 224)          # VGG16 input size
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------- Data split (stratified) ----------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------- Training (may change later) ----------
BATCH_SIZE = 16

# ---------- Classes ----------
# Original folder name on disk -> label shown to users
FOLDER_TO_LABEL = {
    "Bacterial Pustule": "Bacterial Pustule",
    "Frogeye Leaf Spot": "Frogeye Leaf Spot",
    "Healty": "Healthy Soybean Leaf",   # folder spelling kept as-is on disk
    "Rust": "Rust",
    "Sudden Death Syndrome": "Sudden Death Syndrome",
    "Target Leaf Spot": "Target Leaf Spot",
    "Yellow Mosaic": "Yellow Mosaic",
}

# Provisional 4-class selection (to be validated against local relevance)
SELECTED_FOLDERS = ["Healty", "Bacterial Pustule", "Frogeye Leaf Spot", "Yellow Mosaic"]


def list_image_files(folder: Path):
    """Return a sorted list of image files in a folder (case-insensitive extensions)."""
    return sorted(
        p for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

# Images that must stay in the same split (near-duplicates found by eye)
KEEP_TOGETHER = [
    ("Rust", ["Rust (22).jpg", "Rust (23).jpg"]),
]