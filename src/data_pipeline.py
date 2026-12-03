import json

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers
from keras.applications.vgg16 import preprocess_input

import config

AUTOTUNE = tf.data.AUTOTUNE

# Augmentation is used on TRAINING data only.
# Colour changes are kept mild on purpose: colour is itself a symptom (yellowing).
augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.06),          # about +-22 degrees
    layers.RandomZoom((-0.2, 0.0)),         # zoom IN only, so no empty borders from zooming
    layers.RandomTranslation(0.1, 0.1),
    layers.RandomBrightness(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")


def load_class_names():
    with open(config.MODELS_DIR / "class_names.json", encoding="utf-8") as f:
        return json.load(f)["class_names"]


def load_splits():
    """Return {'train': (X, y), 'val': (X, y), 'test': (X, y)}; X is uint8 (N,224,224,3)."""
    images = np.load(config.CACHE_DIR / "images_224.npy")
    meta = pd.read_csv(config.CACHE_DIR / "metadata.csv")
    splits = pd.read_csv(config.REPORTS_DIR / "splits.csv")

    # make sure the cache and the split list refer to the same files
    assert (meta.loc[splits["idx"], "file"].values == splits["file"].values).all(), \
        "cache and splits.csv do not match - rerun build_cache.py and make_splits.py"

    data = {}
    for name in ("train", "val", "test"):
        rows = splits[splits["split"] == name]
        data[name] = (images[rows["idx"].values], rows["label"].values.astype("int32"))
    return data


def make_dataset(X, y, training):
    """tf.data pipeline. Order: batch -> augment (train only) -> preprocess_input."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(len(X), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.batch(config.BATCH_SIZE)
    if training:
        ds = ds.map(lambda x, lab: (augmentation(tf.cast(x, tf.float32), training=True), lab),
                    num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, lab: (preprocess_input(tf.cast(x, tf.float32)), lab),
                num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)