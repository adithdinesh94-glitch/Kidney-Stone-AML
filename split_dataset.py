import os
import random
import shutil
from pathlib import Path

random.seed(42)

SOURCE_DIR = Path("dataset")
OUTPUT_DIR = Path("dataset_split")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

classes = ["Normal", "stone"]

for cls in classes:

    source_folder = SOURCE_DIR / cls

    images = list(source_folder.glob("*"))

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    for split_name, split_images in {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }.items():

        destination = OUTPUT_DIR / split_name / cls
        destination.mkdir(parents=True, exist_ok=True)

        for img in split_images:
            shutil.copy(img, destination / img.name)

    print(f"{cls}")
    print(f"Train: {len(train_images)}")
    print(f"Val: {len(val_images)}")
    print(f"Test: {len(test_images)}")
    print("-" * 30)

print("Dataset split completed!")