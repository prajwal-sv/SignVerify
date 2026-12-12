# main.py - the backend (server) of SignVerify
# Run it from inside the "backend" folder.

import io
import json
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from tensorflow import keras

# ----- 1. Load the model (only one time) -----
model = keras.models.load_model("../models/signature_model.keras")
model.load_weights("../models/signverify_best.weights.h5")   # use the BEST weights

# ----- 2. Load the threshold -----
with open("../outputs/threshold.json") as f:
    threshold = json.load(f)["threshold"]

print("Model ready. Threshold =", threshold)


# ----- 3. Prepare an image (same as the notebook) -----
def prepare_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("L")   # grayscale

    # resize to fit in 150 x 100, without stretching
    scale = min(150 / img.width, 100 / img.height)
    img = img.resize((int(img.width * scale), int(img.height * scale)))

    # put it in the middle of a white 150 x 100 picture
    white = Image.new("L", (150, 100), 255)
    x = (150 - img.width) // 2
    y = (100 - img.height) // 2
    white.paste(img, (x, y))

    # numbers 0..255 -> -1..1
    arr = np.array(white, dtype=np.float32) / 127.5 - 1
    return arr.reshape(100, 150, 1)


# ----- 4. Create the server -----
app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/verify")
async def verify(reference: UploadFile = File(...), comparison: UploadFile = File(...)):

    # only allow images
    if not reference.content_type.startswith("image/") or not comparison.content_type.startswith("image/"):
        return {"error": "Please upload image files only (PNG or JPG)."}

    # prepare both images
    img1 = prepare_image(await reference.read())
    img2 = prepare_image(await comparison.read())

    # get 128 numbers for each image
    emb = model.predict(np.array([img1, img2]), verbose=0)

    # distance between the two signatures
    distance = float(np.linalg.norm(emb[0] - emb[1]))

    # change distance (0 to 2) into a percentage
    similarity = (1 - distance / 2) * 100

    if distance < threshold:
        prediction = "same_writer"
    else:
        prediction = "different_writer"

    return {
        "similarity": round(similarity, 1),
        "distance": round(distance, 2),
        "prediction": prediction,
    }


# ----- 5. Show the website (the frontend folder) -----
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")