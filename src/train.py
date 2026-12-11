import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src import config
from src.preprocessing import preprocess_image
from src.model import build_cnn

# ---------- settings (you can change these) ----------
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
MAX_TRAIN_PAIRS = 8000     # use fewer pairs = faster training

# ---------- GPU (does nothing if you have no GPU) ----------
gpus = tf.config.list_physical_devices("GPU")
print("GPUs found:", gpus)
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)

# ---------- folders ----------
model_dir = os.path.join(config.ROOT, "models")
output_dir = os.path.join(config.ROOT, "outputs")
os.makedirs(model_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# ---------- step 1: read the pairs ----------
train_df = pd.read_csv(os.path.join(config.PROCESSED_DIR, "pairs_train.csv"))
val_df = pd.read_csv(os.path.join(config.PROCESSED_DIR, "pairs_val.csv"))

if len(train_df) > MAX_TRAIN_PAIRS:
    train_df = train_df.sample(n=MAX_TRAIN_PAIRS, random_state=1).reset_index(drop=True)
print("train pairs:", len(train_df), "| val pairs:", len(val_df))

# ---------- step 2: load every image one time ----------
images = {}
paths = set(train_df["img1"]) | set(train_df["img2"]) | set(val_df["img1"]) | set(val_df["img2"])
for p in paths:
    images[p] = preprocess_image(os.path.join(config.ROOT, p))
print("images loaded:", len(images))

# ---------- step 3: build the Siamese model ----------
cnn = build_cnn()          # ONE cnn, used for both images

input1 = keras.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, 1))
input2 = keras.Input(shape=(config.IMG_HEIGHT, config.IMG_WIDTH, 1))
emb1 = cnn(input1)
emb2 = cnn(input2)
# distance between the two embeddings (small = similar)
distance = layers.Lambda(
    lambda t: tf.sqrt(tf.reduce_sum(tf.square(t[0] - t[1]), axis=1, keepdims=True) + 1e-9)
)([emb1, emb2])
model = keras.Model([input1, input2], distance)


def contrastive_loss(label, distance):
    # label 1 = same writer      -> distance should be small
    # label 0 = different writer -> distance should be big (more than 1)
    label = tf.reshape(tf.cast(label, tf.float32), (-1, 1))
    same = label * tf.square(distance)
    different = (1 - label) * tf.square(tf.maximum(1.0 - distance, 0))
    return 0.5 * tf.reduce_mean(same + different)


model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss=contrastive_loss)


# ---------- step 4: small helper functions ----------
def get_batch(df, start):
    # take BATCH_SIZE rows from the table and turn them into arrays
    part = df.iloc[start:start + BATCH_SIZE]
    a = np.array([images[p] for p in part["img1"]])
    b = np.array([images[p] for p in part["img2"]])
    y = part["label"].values.astype("float32")
    return a, b, y


def get_val_distances():
    result = []
    for start in range(0, len(val_df), BATCH_SIZE):
        a, b, y = get_batch(val_df, start)
        d = model.predict_on_batch([a, b])
        result.extend(np.array(d).flatten())
    return np.array(result)


def find_best_threshold(distances, labels):
    # try thresholds 0.00, 0.01, ... 2.00 and keep the most accurate one
    best_t = 0.5
    best_acc = 0
    for i in range(201):
        t = i / 100
        predicted = (distances < t).astype("float32")   # small distance = same writer
        acc = np.mean(predicted == labels)
        if acc > best_acc:
            best_acc = acc
            best_t = t
    return best_t, float(best_acc)


# ---------- step 5: train ----------
best_acc = 0
val_labels = val_df["label"].values.astype("float32")

for epoch in range(1, EPOCHS + 1):
    train_df = train_df.sample(frac=1).reset_index(drop=True)   # mix the pairs

    losses = []
    for start in range(0, len(train_df), BATCH_SIZE):
        a, b, y = get_batch(train_df, start)
        loss = model.train_on_batch([a, b], y)
        losses.append(float(loss))

    val_distances = get_val_distances()
    threshold, val_acc = find_best_threshold(val_distances, val_labels)
    print(f"epoch {epoch}/{EPOCHS} | loss {np.mean(losses):.4f} | "
          f"val accuracy {val_acc:.4f} | threshold {threshold:.2f}")

    # ---------- step 6: save the best model ----------
    if val_acc > best_acc:
        best_acc = val_acc
        cnn.save_weights(os.path.join(model_dir, "signverify_best.weights.h5"))
        with open(os.path.join(output_dir, "threshold.json"), "w") as f:
            json.dump({"threshold": threshold, "val_accuracy": val_acc}, f)
        print("   saved best model")

print("finished. best validation accuracy:", best_acc)