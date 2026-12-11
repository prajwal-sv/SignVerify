import os

# main project folder
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# where the images are
GENUINE_DIR = os.path.join(ROOT, "data", "raw", "cedar", "full_org")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

# image size
IMG_HEIGHT = 100
IMG_WIDTH = 150

# pair settings
SEED = 42
TRAIN_RATIO = 0.70      # 70% writers for training
VAL_RATIO = 0.15        # 15% writers for validation, rest for testing
PAIRS_PER_WRITER = 120  # same-writer pairs we take from each writer

# training settings
BATCH_SIZE = 32

