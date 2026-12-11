
from pathlib import Path
import csv
import cv2
import numpy as np
import math

REPORT_DIR = Path(
    r"D:\Geek_Project\datasets\real_fruit_photos\reports"
)

MANIFEST = REPORT_DIR / "real_photo_manifest.csv"

with MANIFEST.open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:
    records = list(csv.DictReader(f))

cell_w = 300
cell_h = 340
columns = 4
per_page = 20

for page_start in range(0, len(records), per_page):
    page_records = records[
        page_start:page_start + per_page
    ]

    rows = math.ceil(len(page_records) / columns)

    canvas = np.full(
        (rows * cell_h, columns * cell_w, 3),
        245,
        dtype=np.uint8
    )

    for i, record in enumerate(page_records):
        path = Path(record["representative_path"])

        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)

            if image is None:
                continue

            h, w = image.shape[:2]

            scale = min(
                (cell_w - 16) / w,
                (cell_h - 75) / h
            )

            nw = int(w * scale)
            nh = int(h * scale)

            image = cv2.resize(image, (nw, nh))

            x = (i % columns) * cell_w
            y = (i // columns) * cell_h

            ox = x + (cell_w - nw) // 2
            oy = y + 8

            canvas[
                oy:oy + nh,
                ox:ox + nw
            ] = image

            image_id = record["image_id"]
            candidate = record["candidate_class"]

            cv2.putText(
                canvas,
                f"{image_id}  {candidate}",
                (x + 8, y + cell_h - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2
            )

            cv2.putText(
                canvas,
                path.name[:30],
                (x + 8, y + cell_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (60, 60, 60),
                1
            )

        except Exception as exc:
            print("ERROR:", path, exc)

    page_number = page_start // per_page + 1

    output = REPORT_DIR / (
        f"real_photo_review_page_{page_number}.jpg"
    )

    success, encoded = cv2.imencode(".jpg", canvas)

    if success:
        encoded.tofile(str(output))
        print("Saved:", output)

print("Total reviewed images:", len(records))
print("Preview pages:", math.ceil(len(records) / per_page))
