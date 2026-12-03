import json
import sys

import keras
import numpy as np
from keras.applications.vgg16 import preprocess_input

import config
from image_utils import load_for_model

MODEL_FILE = "vgg16_finetuned_best.keras"

# Provisional warning level, chosen from outputs/reports/threshold_analysis.csv.
# Model scores are NOT calibrated probabilities. Recheck with real field photos.
UNCERTAIN_BELOW = 0.90

SCOPE_NOTE = ("This tool only recognizes 4 conditions: Healthy Soybean Leaf, Bacterial Pustule, "
              "Frogeye Leaf Spot and Yellow Mosaic. Other diseases or problems may be wrongly "
              "identified as one of these.")

DISCLAIMER = ("This is a preliminary prediction from an AI model trained on a limited set of "
              "photos. It is not a substitute for diagnosis by an agricultural expert.")

UNCERTAIN_NOTE = ("The model is not sure about this photo. Do not rely on this result. Retake the "
                  "photo (one leaf, in focus, in daylight) and consult an agricultural expert.")

_model = None
_class_names = None


def _load():
    global _model, _class_names
    if _model is None:
        _model = keras.models.load_model(config.MODELS_DIR / MODEL_FILE)
        with open(config.MODELS_DIR / "class_names.json", encoding="utf-8") as f:
            _class_names = json.load(f)["class_names"]
    return _model, _class_names


def predict_image(path, top_k=3):
    """Predict the condition of one leaf photo. Preprocessing is identical to training."""
    model, class_names = _load()
    x = load_for_model(path).astype("float32")        # EXIF rotation, RGB, 224x224 (same function as the cache)
    x = preprocess_input(x[None, ...])                # VGG16 preprocessing, applied once
    probs = model.predict(x, verbose=0)[0]

    order = np.argsort(probs)[::-1][:top_k]
    top = [{"class": class_names[i], "score": float(probs[i])} for i in order]
    uncertain = top[0]["score"] < UNCERTAIN_BELOW
    return {
        "predicted_class": top[0]["class"],
        "score": top[0]["score"],
        "top_k": top,
        "uncertain": uncertain,
        "uncertain_note": UNCERTAIN_NOTE if uncertain else None,
        "scope_note": SCOPE_NOTE,
        "disclaimer": DISCLAIMER,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python src/predict.py "path/to/leaf_photo.jpg"')
    r = predict_image(sys.argv[1])
    label = "Best guess (UNCERTAIN)" if r["uncertain"] else "Prediction"
    print(f"\n{label}: {r['predicted_class']}")
    print(f"Model score: {r['score']:.3f}")
    print("Top scores :")
    for item in r["top_k"]:
        print(f"   {item['class']:22s} {item['score']:.3f}")
    if r["uncertain"]:
        print("\nWARNING: " + r["uncertain_note"])
    else:
        print("\nNote: a high model score does not guarantee that the answer is correct.")
    print("\nScope: " + r["scope_note"])
    print("\n" + r["disclaimer"])