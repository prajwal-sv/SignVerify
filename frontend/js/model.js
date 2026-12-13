// model.js - runs the SignVerify model inside the browser with TensorFlow.js
// (no server needed: the images never leave the visitor's computer)

const IMG_WIDTH = 150;
const IMG_HEIGHT = 100;
const MODEL_THRESHOLD = 0.59;      // same as outputs/threshold.json

let model = null;                  // the model is loaded only once


// ===== 1. Build the same CNN as in the notebook =====
function buildCNN() {
    const cnn = tf.sequential();

    // 4 blocks: Conv -> BatchNorm -> ReLU -> MaxPool
    const filtersList = [32, 64, 128, 128];
    for (let i = 0; i < filtersList.length; i++) {
        if (i === 0) {
            cnn.add(tf.layers.conv2d({ inputShape: [IMG_HEIGHT, IMG_WIDTH, 1], filters: filtersList[i], kernelSize: 3, padding: "same" }));
        } else {
            cnn.add(tf.layers.conv2d({ filters: filtersList[i], kernelSize: 3, padding: "same" }));
        }
        cnn.add(tf.layers.batchNormalization());
        cnn.add(tf.layers.activation({ activation: "relu" }));
        cnn.add(tf.layers.maxPooling2d({ poolSize: 2 }));
    }

    cnn.add(tf.layers.flatten());
    cnn.add(tf.layers.dense({ units: 256, activation: "relu" }));
    cnn.add(tf.layers.dropout({ rate: 0.3 }));
    cnn.add(tf.layers.dense({ units: 128 }));   // the 128-number embedding
    return cnn;
}


// ===== 2. Load the trained weights (made by export_weights.py) =====
async function getModel() {
    if (model !== null) {
        return model;                  // already loaded
    }

    const cnn = buildCNN();

    // the list of weight shapes, and all the numbers in one binary file
    const info = await (await fetch("model/weights.json")).json();
    const buffer = await (await fetch("model/weights.bin")).arrayBuffer();
    const allNumbers = new Float32Array(buffer);

    // cut the long list of numbers into one piece per weight
    const weights = [];
    let start = 0;
    for (const shape of info.shapes) {
        let size = 1;
        for (const s of shape) {
            size = size * s;
        }
        weights.push(tf.tensor(allNumbers.slice(start, start + size), shape));
        start = start + size;
    }

    // give each layer its own weights, in the order the notebook saved them
    let next = 0;
    for (const layer of cnn.layers) {
        const count = layer.weights.length;     // 0 for ReLU, MaxPool, Flatten, Dropout
        if (count > 0) {
            layer.setWeights(weights.slice(next, next + count));
            next = next + count;
        }
    }
    model = cnn;
    return model;
}


// ===== 3. Prepare an image (same steps as the notebook) =====

// the "bicubic" filter that Python's Pillow uses when it shrinks an image
function bicubic(x) {
    const a = -0.5;
    x = Math.abs(x);
    if (x < 1) { return ((a + 2) * x - (a + 3)) * x * x + 1; }
    if (x < 2) { return (((x - 5) * x + 8) * x - 4) * a; }
    return 0;
}

// resize a gray picture in one direction (width or height), like Pillow
// data = list of rows (or columns), size = old length, newSize = new length
function resizeLine(line, size, newSize) {
    const scale = size / newSize;
    const filterScale = Math.max(scale, 1);
    const support = 2 * filterScale;
    const result = new Uint8ClampedArray(newSize);

    for (let i = 0; i < newSize; i++) {
        const center = (i + 0.5) * scale;
        const first = Math.max(0, Math.floor(center - support + 0.5));
        const last = Math.min(size, Math.floor(center + support + 0.5));

        let total = 0;
        let weightSum = 0;
        for (let x = first; x < last; x++) {
            const w = bicubic((x - center + 0.5) / filterScale);
            total = total + line[x] * w;
            weightSum = weightSum + w;
        }
        result[i] = Math.round(total / weightSum);    // keep whole numbers 0..255
    }
    return result;
}

async function prepareImage(file) {
    // open the image file
    const img = new Image();
    img.src = URL.createObjectURL(file);
    await img.decode();
    const w = img.naturalWidth;
    const h = img.naturalHeight;

    // read the full-size pixels (transparent parts become white)
    const big = document.createElement("canvas");
    big.width = w;
    big.height = h;
    const bigCtx = big.getContext("2d", { willReadFrequently: true });
    bigCtx.fillStyle = "white";
    bigCtx.fillRect(0, 0, w, h);
    bigCtx.drawImage(img, 0, 0);
    const pixels = bigCtx.getImageData(0, 0, w, h).data;

    // grayscale (same formula as Pillow)
    let gray = new Uint8ClampedArray(w * h);
    for (let i = 0; i < gray.length; i++) {
        gray[i] = (pixels[i * 4] * 19595 + pixels[i * 4 + 1] * 38470 + pixels[i * 4 + 2] * 7471 + 32768) >> 16;
    }

    // new size that fits in 150 x 100 without stretching
    const scale = Math.min(IMG_WIDTH / w, IMG_HEIGHT / h);
    const newW = Math.max(1, Math.floor(w * scale));
    const newH = Math.max(1, Math.floor(h * scale));

    // shrink: first the width of every row ...
    const wide = new Uint8ClampedArray(newW * h);
    for (let y = 0; y < h; y++) {
        wide.set(resizeLine(gray.subarray(y * w, (y + 1) * w), w, newW), y * newW);
    }
    // ... then the height of every column
    const small = new Uint8ClampedArray(newW * newH);
    for (let x = 0; x < newW; x++) {
        const column = new Uint8ClampedArray(h);
        for (let y = 0; y < h; y++) { column[y] = wide[y * newW + x]; }
        const done = resizeLine(column, h, newH);
        for (let y = 0; y < newH; y++) { small[y * newW + x] = done[y]; }
    }

    // put it in the middle of a white 150 x 100 picture, and change 0..255 to -1..1
    const result = new Float32Array(IMG_WIDTH * IMG_HEIGHT).fill(255 / 127.5 - 1);
    const left = Math.floor((IMG_WIDTH - newW) / 2);
    const top = Math.floor((IMG_HEIGHT - newH) / 2);
    for (let y = 0; y < newH; y++) {
        for (let x = 0; x < newW; x++) {
            result[(top + y) * IMG_WIDTH + left + x] = small[y * newW + x] / 127.5 - 1;
        }
    }
    return result;
}


// ===== 4. Compare two signatures =====
async function verifyInBrowser(file1, file2) {
    const cnn = await getModel();
    const img1 = await prepareImage(file1);
    const img2 = await prepareImage(file2);

    // put both images in one batch: shape [2, 100, 150, 1]
    const batch = new Float32Array(img1.length * 2);
    batch.set(img1, 0);
    batch.set(img2, img1.length);

    // run the model, then L2-normalize each embedding (length 1)
    const embeddings = tf.tidy(function () {
        const input = tf.tensor(batch, [2, IMG_HEIGHT, IMG_WIDTH, 1]);
        const output = cnn.predict(input);
        const length = tf.sqrt(tf.sum(tf.square(output), 1, true));
        return output.div(length).arraySync();
    });

    // distance between the two embeddings
    let sum = 0;
    for (let i = 0; i < embeddings[0].length; i++) {
        const diff = embeddings[0][i] - embeddings[1][i];
        sum = sum + diff * diff;
    }
    const distance = Math.sqrt(sum);

    // same output format as the Python backend
    const similarity = Math.max(0, 1 - distance / 2) * 100;
    return {
        similarity: Math.round(similarity * 10) / 10,
        distance: Math.round(distance * 100) / 100,
        prediction: distance < MODEL_THRESHOLD ? "same_writer" : "different_writer",
    };
}


// start loading the model as soon as the page opens
getModel().catch(function (err) {
    console.log("Model could not load yet:", err);
});
