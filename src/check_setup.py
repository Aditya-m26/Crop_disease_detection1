import sys
import random

import numpy as np
import tensorflow as tf
import sklearn
import PIL
import imagehash  # noqa: F401  (only checking that it imports)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("Python      :", sys.version.split()[0])
print("TensorFlow  :", tf.__version__)
print("Keras       :", tf.keras.__version__)
print("NumPy       :", np.__version__)
print("scikit-learn:", sklearn.__version__)
print("Pillow      :", PIL.__version__)
print("GPUs found  :", tf.config.list_physical_devices("GPU"))
print("Setup OK")