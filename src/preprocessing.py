import numpy as np
from PIL import Image

from src import config


def preprocess_image(image):
    # image can be a file path or a PIL image
    if isinstance(image, str):
        image = Image.open(image)

    # 1. grayscale
    image = image.convert("L")

    # 2. resize but keep the shape of the signature
    w, h = image.size
    scale = min(config.IMG_WIDTH / w, config.IMG_HEIGHT / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    image = image.resize((new_w, new_h))

    # put it in the middle of a white background
    canvas = Image.new("L", (config.IMG_WIDTH, config.IMG_HEIGHT), 255)
    canvas.paste(image, ((config.IMG_WIDTH - new_w) // 2, (config.IMG_HEIGHT - new_h) // 2))

    # 3. normalize (pixel values from 0-255 to -1 to 1)
    arr = np.array(canvas, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5

    # shape (height, width, 1)  
    return arr[:, :, np.newaxis]