import numpy as np
from PIL import Image, ImageOps

import config


def open_rgb_upright(path, preview_max=None):
    """Open an image, apply the EXIF rotation tag, and convert to RGB.

    preview_max: if given, decode a reduced-size version quickly
    (for hashing/previews only, never for the final model input).
    """
    with Image.open(path) as im:
        if preview_max:
            im.draft("RGB", (preview_max, preview_max))   # fast reduced decode for JPEG
        im = ImageOps.exif_transpose(im)                  # fix sideways/upside-down photos
        im = im.convert("RGB")                            # force 3 channels
        if preview_max:
            im.thumbnail((preview_max, preview_max))
        return im


def load_for_model(path, size=config.IMG_SIZE):
    """THE one function that turns a photo file into model input.

    Returns a uint8 array of shape (224, 224, 3). Training data and, later,
    farmer uploads must both go through exactly this function.
    """
    with Image.open(path) as im:
        im.draft("RGB", (size[0] * 2, size[1] * 2))       # fast JPEG decode, stays >= 2x target size
        im = ImageOps.exif_transpose(im)                  # apply rotation tag
        im = im.convert("RGB")                            # force 3 channels
        im = im.resize(size, Image.Resampling.LANCZOS)    # whole image -> 224x224 (mild squash)
        return np.asarray(im, dtype=np.uint8)