import keras
from keras import layers
from keras.applications import VGG16

import config


def build_model(num_classes, learning_rate=1e-3):
    """VGG16 (ImageNet weights, frozen) + GlobalAveragePooling + Dense(128) + Dropout + softmax."""
    base = VGG16(weights="imagenet", include_top=False,
                 input_shape=(*config.IMG_SIZE, 3), name="vgg16")
    base.trainable = False                                   # freeze the pretrained layers

    inputs = keras.Input(shape=(*config.IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="soybean_vgg16")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",             # integer labels 0..3
        metrics=["accuracy"],
    )
    return model, base