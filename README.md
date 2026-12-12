# SignVerify - Signature Pattern Recognition

A deep learning system that compares two signature images and predicts whether they were written by the **same person**. It uses a **Siamese convolutional neural network** trained on the CEDAR signature dataset. The trained model runs **inside the web browser**, so no server is needed.

**Live demo:** https://signverify-frontend.vercel.app/

**Author:** Prajwal Wankhede - [LinkedIn](https://www.linkedin.com/in/prajwal-wankhede-22388628a/) - [GitHub](https://github.com/prajwal-sv)

> This is a student project, not a forensic tool. About 1 in 5 answers can be wrong. Do not use it to make real decisions about documents.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [How it works](#2-how-it-works)
3. [Dataset](#3-dataset)
4. [Model architecture](#4-model-architecture)
5. [Training](#5-training)
6. [Results](#6-results)
7. [Website and deployment](#7-website-and-deployment)
8. [Project structure](#8-project-structure)
9. [How to run it](#9-how-to-run-it)
10. [API reference](#10-api-reference)
11. [Tech stack](#11-tech-stack)
12. [Limitations and future work](#12-limitations-and-future-work)

---

## 1. Project overview

| Item | Detail |
|---|---|
| Problem | Given two signature images, decide if the same writer produced both |
| Approach | Siamese CNN that turns each signature into a 128-number embedding, then compares the distance |
| Dataset | CEDAR (55 writers, 24 genuine + 24 forged signatures each) |
| Output | Similarity percentage, distance, and "Same writer" / "Different writer" |
| Frameworks | TensorFlow / Keras (training), TensorFlow.js (browser), FastAPI (optional local API) |
| Hosting | Vercel (static site, free) |

---

## 2. How it works

Both images go through the same steps and the **same network with the same weights**.

1. **Upload** a reference signature and a signature to check.
2. **Preprocess** each image: convert to grayscale, resize to 150 x 100 pixels without stretching (aspect ratio kept), pad with white, and scale pixel values from 0..255 to -1..1.
3. **Embed:** the shared CNN turns each image into a 128-number vector, L2-normalized (length 1).
4. **Measure** the Euclidean distance between the two vectors. It is always between 0 (identical) and 2.
5. **Decide:** if the distance is below the threshold (**0.59**), the answer is "Same writer".
6. **Show** the similarity score: `similarity = (1 - distance / 2) * 100`.

```
 Image 1 --> preprocess --> CNN --\
                                   >--> distance --> < 0.59 ? --> Same / Different writer
 Image 2 --> preprocess --> CNN --/      (same weights)
```

---

## 3. Dataset

**CEDAR signature dataset** (Kaggle: `shreelakshmigp/cedardataset`).

| Item | Value |
|---|---|
| Writers | 55 |
| Genuine signatures per writer | 24 |
| Forged signatures per writer | 24 |
| Total images | 1,320 genuine + 1,320 forged |
| File names | `original_12_5.png` (writer 12, sample 5) |

### Split by writer, not by image

Writers are divided into three groups, and a writer is only ever in one group. The test writers are therefore **never seen** during training.

| Set | Writers | Pairs |
|---|---|---|
| Train (70%) | 38 | 7,600 |
| Validation (15%) | 8 | 1,600 |
| Test (15%) | 9 | 1,800 |

### Pairs

- **Label 1:** two genuine signatures of the same writer
- **Label 0:** genuine signatures of two different writers
- Equal numbers of both labels (100 pairs of each per writer)
- Saved as CSV files with columns `img1, img2, label`

---

## 4. Model architecture

One CNN is used for both images. About **2 million trainable parameters** (7.8 MB).

| Layer | Output shape |
|---|---|
| Input (grayscale image) | 100 x 150 x 1 |
| Conv 32 + BatchNorm + ReLU + MaxPool | 50 x 75 x 32 |
| Conv 64 + BatchNorm + ReLU + MaxPool | 25 x 37 x 64 |
| Conv 128 + BatchNorm + ReLU + MaxPool | 12 x 18 x 128 |
| Conv 128 + BatchNorm + ReLU + MaxPool | 6 x 9 x 128 |
| Flatten | 6912 |
| Dense 256 + ReLU + Dropout 0.3 | 256 |
| Dense 128 + L2 normalize (embedding) | 128 |

All convolutions use a 3 x 3 kernel with `same` padding.

The Siamese model feeds two images through this CNN, then computes the Euclidean distance of the two embeddings.

**Loss: contrastive loss** with margin 1.0:

- Same writer (label 1): `distance^2` (pull the pair together)
- Different writer (label 0): `max(1 - distance, 0)^2` (push the pair apart)

---

## 5. Training

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.0005 |
| Batch size | 16 pairs |
| Epochs | 10 |
| Loop | `train_on_batch` (simple loop, no custom training step) |
| Hardware | Laptop CPU, 8 GB RAM |
| Image size | 100 x 150 (low memory use) |

After each epoch, the model is checked on the validation writers and the best distance threshold is searched from 0.00 to 2.00 in steps of 0.01. The weights with the best validation accuracy are saved. **The best model came from epoch 4** (validation accuracy 85.1%, threshold 0.59).

Training uses the images loaded once into memory, to keep RAM use low.

---

## 6. Results

Measured on 1,800 test pairs from the 9 writers the model never saw while training.

| Metric | Value |
|---|---|
| Test accuracy | 80.3% |
| AUC | 0.878 |
| FAR (different writers wrongly accepted) | 25.2% |
| FRR (same writer wrongly rejected) | 14.2% |
| EER (FAR = FRR) | 19.6% |
| Validation accuracy (best epoch) | 85.1% |
| Skilled forgeries caught (216 tests) | 70.4% |

**Notes**

- Training loss kept falling after epoch 4 while validation accuracy dropped, which means the model started to overfit. The best epoch was therefore kept.
- Forgery detection compares one genuine signature with each forgery of the same writer. A forgery counts as caught when the distance is at or above the threshold.

Plots are in `outputs/plots/`: `training_curves.png` and `roc_curve.png`.

---

## 7. Website and deployment

The website is plain HTML, CSS and JavaScript. It has two upload boxes with previews, a Verify button, an animated score, a distance meter with the threshold marked, a result badge, and sections explaining the model, results and developer.

### The model runs in the browser

The trained weights are exported to `frontend/model/` and loaded by **TensorFlow.js**. Preprocessing is done in JavaScript and copies Python's Pillow grayscale and bicubic resize, so results match Python.

**Check:** on 5 test image pairs, browser distances matched the Python backend with a maximum difference of 0.000.

Benefits:

- Free hosting on a static host (no server, no quota)
- Fast, with no upload and no server wake-up
- Private: signature images never leave the visitor's computer

### Hosting

The `frontend` folder is deployed to **Vercel** as a static site (Root Directory `frontend`, Framework Preset `Other`, no build command).

### Optional: FastAPI backend

`backend/main.py` is a local API version that uses the same model through Python. It was kept for testing and as a second way to run the system.

---

## 8. Project structure

```
SignVerify/
|-- backend/
|   `-- main.py                 FastAPI server (local API version)
|-- frontend/                   the deployed website
|   |-- index.html
|   |-- vercel.json
|   |-- css/style.css
|   |-- js/
|   |   |-- app.js              page behaviour: preview, verify, animations
|   |   |-- model.js            model + preprocessing in the browser
|   |   `-- tf.min.js           TensorFlow.js
|   `-- model/
|       |-- weights.bin         trained weights (about 8 MB)
|       `-- weights.json        weight shapes
|-- models/                     trained Keras model (not in the repo)
|   |-- signature_model.keras
|   `-- signverify_best.weights.h5
|-- notebooks/
|   `-- SignVerify.ipynb        data, pairs, model, training, evaluation
|-- outputs/
|   |-- threshold.json          {"threshold": 0.59, "val_accuracy": 0.8512}
|   `-- plots/                  training curves, ROC curve
|-- data/                       CEDAR dataset and pair CSVs (not in the repo)
|-- export_weights.py           converts trained weights for the browser
`-- README.md
```

---

## 9. How to run it

### A. Open the website locally (no Python needed)

```bash
cd frontend
python -m http.server 8002
```

Open http://127.0.0.1:8002.

### B. Train the model

1. Download CEDAR from Kaggle and place it as `data/raw/cedar/full_org` and `data/raw/cedar/full_forg`.
2. Install packages:
   ```bash
   pip install tensorflow numpy pandas pillow scikit-learn matplotlib notebook
   ```
3. Open `notebooks/SignVerify.ipynb` and run all cells from top to bottom. About 3-6 minutes per epoch on a laptop CPU.

The notebook saves the pair CSVs, `models/signverify_best.weights.h5`, `outputs/threshold.json` and the plots.

### C. Export the model to the browser

After training, run from the main folder:

```bash
python export_weights.py
```

This rewrites `frontend/model/weights.bin` and `weights.json`. If the threshold changed, also update `MODEL_THRESHOLD` in `frontend/js/model.js` and the numbers shown in `index.html`.

### D. Run the Python API (optional)

```bash
pip install fastapi uvicorn python-multipart
cd backend
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs to test it.

**Windows note:** use the same Python environment you trained in (TensorFlow 2.22, Keras 3.16), because the saved model needs a matching version.

---

## 10. API reference

The optional backend exposes two endpoints.

### `GET /health`

```json
{"status": "ok"}
```

### `POST /verify`

Form data with two image files (PNG or JPG): `reference` and `comparison`.

```json
{"similarity": 87.4, "distance": 0.31, "prediction": "same_writer"}
```

| Field | Meaning |
|---|---|
| `similarity` | Percentage from 0 to 100 |
| `distance` | Distance between the embeddings, 0 to 2 |
| `prediction` | `same_writer` if distance < 0.59, otherwise `different_writer` |

A non-image file returns `{"error": "Please upload image files only (PNG or JPG)."}`.

---

## 11. Tech stack

| Area | Tools |
|---|---|
| Training | Python, TensorFlow / Keras, NumPy, pandas, Pillow, scikit-learn, Matplotlib |
| Browser model | TensorFlow.js |
| Optional API | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript (no framework) |
| Hosting | Vercel |

---

## 12. Limitations and future work

- **Accuracy:** 80.3% test accuracy with a 19.6% EER. The model is far from forensic quality.
- **Small dataset:** only 55 writers, and all signatures come from one dataset. Other scanners, pens and paper may give worse results.
- **Skilled forgeries:** 29.6% of forgeries in the test were accepted as genuine.
- **Image quality:** clear scans or photos on white paper work best.
- **Ideas for improvement:**
  - Data augmentation (small shifts, rotations, noise)
  - Training with forged signatures as hard negative pairs
  - Triplet loss, or a deeper pretrained backbone
  - Larger images and more training pairs
  - Testing on other datasets (GPDS, BHSig260)

---

## Acknowledgements

- CEDAR signature dataset, Center of Excellence for Document Analysis and Recognition (University at Buffalo)
- TensorFlow, Keras, TensorFlow.js and FastAPI
