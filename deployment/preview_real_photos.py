from pathlib import Path
from collections import defaultdict
import hashlib
import random
import cv2
import numpy as np

ROOT = Path(r"D:\Geek_Project\datasets\real_fruit_photos\raw")
OUTPUT = Path(r"D:\Geek_Project\datasets\real_fruit_photos\reports")

OUTPUT.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 1. 按文件内容去重
unique_images = {}

for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        continue

    digest = hashlib.md5(path.read_bytes()).hexdigest()

    if digest not in unique_images:
        unique_images[digest] = path

images = list(unique_images.values())

# 2. 固定随机种子，保证每次抽样一致
random.seed(42)
sample_count = min(12, len(images))
samples = random.sample(images, sample_count)

# 3. 生成预览拼图
cell_w = 360
cell_h = 420
columns = 3
rows = (sample_count + columns - 1) // columns

canvas = np.full(
    (rows * cell_h, columns * cell_w, 3),
    245,
    dtype=np.uint8
)

for index, path in enumerate(samples):
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if image is None:
            continue

        h, w = image.shape[:2]

        scale = min(
            (cell_w - 20) / w,
            (cell_h - 65) / h
        )

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(image, (new_w, new_h))

        x = (index % columns) * cell_w
        y = (index // columns) * cell_h

        offset_x = x + (cell_w - new_w) // 2
        offset_y = y + 10

        canvas[
            offset_y:offset_y + new_h,
            offset_x:offset_x + new_w
        ] = resized

        label = f"{index + 1}. {path.parent.name}"

        cv2.putText(
            canvas,
            label,
            (x + 10, y + cell_h - 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2
        )

        filename = path.name[:35]

        cv2.putText(
            canvas,
            filename,
            (x + 10, y + cell_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (60, 60, 60),
            1
        )

    except Exception as exc:
        print("Preview error:", path.name, exc)

output_file = OUTPUT / "real_photo_preview.jpg"

success, encoded = cv2.imencode(".jpg", canvas)

if success:
    encoded.tofile(str(output_file))
    print("Preview saved:", output_file)
    print("Unique images:", len(images))
    print("Sample images:", sample_count)
else:
    print("Failed to save preview.")