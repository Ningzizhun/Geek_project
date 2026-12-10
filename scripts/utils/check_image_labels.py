from pathlib import Path

DATASET = Path(r"C:\Fruit Ripeness")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "valid", "test"]:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = {
        p.stem for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    labels = {
        p.stem for p in label_dir.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    print(f"\n========== {split.upper()} ==========")
    print("图片数量：", len(images))
    print("标签数量：", len(labels))
    print("缺少标签的图片：", len(missing_labels))
    print("缺少图片的标签：", len(missing_images))