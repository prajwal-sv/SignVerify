import os
import re
import random
import itertools
import pandas as pd

from src import config

random.seed(config.SEED)

def get_writer_id(filename):
    # original_12_5.png -> writer 12
    name = os.path.splitext(filename)[0]
    numbers = re.findall(r"\d+", name)
    if len(numbers) < 2:
        return None
    return int(numbers[-2])


# 1. Collect images and group them by writer
images = {}

for filename in os.listdir(config.GENUINE_DIR):

    if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
        continue

    writer_id = get_writer_id(filename)

    if writer_id is None:
        continue

    path = os.path.join(config.GENUINE_DIR, filename)

    if writer_id not in images:
        images[writer_id] = []

    images[writer_id].append(path)


# 2. Get all writer IDs
writers = list(images.keys())

print("Total writers:", len(writers))

# 3. Check minimum writers
if len(writers) < 3:
    raise SystemExit("Not enough writers!")


# 4. Shuffle writers
random.shuffle(writers)


# 5. Split writers into train, validation and test
train_end = int(len(writers) * config.TRAIN_RATIO)
val_end = train_end + int(len(writers) * config.VAL_RATIO)

splits = {
    "train": writers[:train_end],
    "val": writers[train_end:val_end],
    "test": writers[val_end:]
}

print("Train writers:", len(splits["train"]))
print("Validation writers:", len(splits["val"]))
print("Test writers:", len(splits["test"]))




def make_pairs(writer_list):

    pairs = []

    # 1. Create same-writer pairs (label = 1)
    for writer in writer_list:
        for i in range(len(images[writer])):
            for j in range(i + 1, len(images[writer])):

                pairs.append((
                    images[writer][i],
                    images[writer][j],
                    1
                ))

    # Count genuine pairs
    same_count = len(pairs)

    # 2. Create different-writer pairs (label = 0)
    for i in range(same_count):

        writer1, writer2 = random.sample(writer_list, 2)

        img1 = random.choice(images[writer1])
        img2 = random.choice(images[writer2])

        pairs.append((img1, img2, 0))

    # 3. Shuffle all pairs
    random.shuffle(pairs)

    # 4. Convert into DataFrame
    df = pd.DataFrame(
        pairs,
        columns=["img1", "img2", "label"]
    )

    return df


# 4. save csv files
os.makedirs(config.PROCESSED_DIR, exist_ok=True)
for name, writer_list in splits.items():
    df = make_pairs(writer_list)
    save_path = os.path.join(config.PROCESSED_DIR, "pairs_" + name + ".csv")
    df.to_csv(save_path, index=False)
    print(name, "- writers:", len(writer_list), "pairs:", len(df))