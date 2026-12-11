
from pathlib import Path
import csv
import cv2
import numpy as np
import math

ROOT = Path(r"D:\Geek_Project")

BASE = (
    ROOT / "datasets" / "real_fruit_photos"
    / "candidate_yolo_dataset"
)

SUMMARY = BASE / "candidate_summary.csv"
IMAGE_DIR = BASE / "images" / "train"

OUTPUT = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "zero_detection_review"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

TILE_W = 480
TILE_H = 380
COLS = 3
ROWS = 3
PER_PAGE = COLS * ROWS

with SUMMARY.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

records = [
    r for r in records
    if int(r["detection_count"]) == 0
]

print("Zero-detection images:", len(records))

for page_index in range(
    math.ceil(len(records) / PER_PAGE)
):
    page_records = records[
        page_index * PER_PAGE:
        (page_index + 1) * PER_PAGE
    ]

    canvas = np.full(
        (ROWS * TILE_H, COLS * TILE_W, 3),
        245,
        dtype=np.uint8
    )

    for i, record in enumerate(page_records):
        image_id = record["image_id"]
        image_path = IMAGE_DIR / (
            image_id + Path(record["filename"]).suffix.lower()
        )

        data = np.fromfile(
            str(image_path), dtype=np.uint8
        )
        image = cv2.imdecode(
            data, cv2.IMREAD_COLOR
        )

        if image is None:
            print("READ ERROR:", image_id)
            continue

        h, w = image.shape[:2]

        scale = min(
            (TILE_W - 20) / w,
            (TILE_H - 65) / h
        )

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
            image, (new_w, new_h)
        )

        col = i % COLS
        row = i // COLS

        x0 = col * TILE_W
        y0 = row * TILE_H

        x = x0 + (TILE_W - new_w) // 2
        y = y0 + 48 + (TILE_H - 65 - new_h) // 2

        canvas[
            y:y + new_h,
            x:x + new_w
        ] = resized

        cv2.putText(
            canvas,
            image_id,
            (x0 + 12, y0 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2
        )

    output_path = OUTPUT / (
        f"zero_detection_page_{page_index + 1}.jpg"
    )

    cv2.imwrite(str(output_path), canvas)
    print("Saved:", output_path)

print("Review pages:", math.ceil(len(records) / PER_PAGE))
print("Output:", OUTPUT)
