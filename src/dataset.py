import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src import config
from src.preprocessing import preprocess_image


class SignaturePairs(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        img1 = preprocess_image(os.path.join(config.ROOT, row["img1"]))
        img2 = preprocess_image(os.path.join(config.ROOT, row["img2"]))
        label = torch.tensor(float(row["label"]))   # 1 = same, 0 = different
        return img1, img2, label


def get_loader(split):
    # split = "train", "val" or "test"
    csv_file = os.path.join(config.PROCESSED_DIR, "pairs_" + split + ".csv")
    dataset = SignaturePairs(csv_file)
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=(split == "train"))