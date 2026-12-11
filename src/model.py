import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src import config


def build_cnn():
    # this CNN turns one signature image into 128 numbers (embedding)
    model = keras.Sequential([
        keras.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, 1)),

        layers.Conv2D(32, 5, padding="same", activation="relu"),
        layers.MaxPooling2D(2),

        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),

        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128),
        layers.UnitNormalization(axis=1),   # makes the length of the embedding 1
    ])
    return model


def get_distance(cnn, img1, img2, training=False):
    # the SAME cnn is used for both images (shared weights)
    emb1 = cnn(img1, training=training)
    emb2 = cnn(img2, training=training)
    # small distance = signatures look similar
    return tf.sqrt(tf.reduce_sum(tf.square(emb1 - emb2), axis=1) + 1e-9)


def contrastive_loss(label, distance, margin=1.0):
    # label 1 (same writer)      -> make the distance small
    # label 0 (different writer) -> make the distance bigger than margin
    same_loss = label * tf.square(distance)
    diff_loss = (1 - label) * tf.square(tf.maximum(margin - distance, 0))
    return 0.5 * tf.reduce_mean(same_loss + diff_loss)