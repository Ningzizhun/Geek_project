


from pathlib import Path
import csv
import cv2
import numpy as np
import math

ROOT = Path(r"D:\Geek_Project")

BASE = (
    ROOT / "datasets" / "real_fruit_photos"
    / "candidate_yolo_dataset_v2_262"
)

SUMMARY = BASE / "candidate_summary.csv"
IMAGE_DIR = BASE / "images" / "train"

RETRY = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "zero_detection_retry_v2_262_640_conf005"
)

RETRY_SUMMARY = RETRY / "retry_summary.csv"
LABEL_DIR = RETRY / "labels"

OUTPUT = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "zero_detection_retry_v2_262_review"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

TILE_W = 640
TILE_H = 520
COLS = 2
ROWS = 3
PER_PAGE = COLS * ROWS

FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==============================
# 检查路径
# ==============================

for path in [SUMMARY, IMAGE_DIR, RETRY_SUMMARY, LABEL_DIR]:
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

# ==============================
# 读取原始零检测清单
# ==============================

with SUMMARY.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    original_records = list(csv.DictReader(f))

zero_ids = {
    r["image_id"]: r
    for r in original_records
    if int(r["detection_count"]) == 0
}

# ==============================
# 读取补检结果
# ==============================

with RETRY_SUMMARY.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    retry_records = list(csv.DictReader(f))

records = [
    r for r in retry_records
    if r["image_id"] in zero_ids
]

records.sort(key=lambda r: r["image_id"])

print("========== RETRY VISUAL REVIEW ==========")
print("Original zero-detection images:", len(zero_ids))
print("Retry records:", len(records))

# ==============================
# 绘制单张图片
# ==============================

def draw_review_image(record):
    image_id = record["image_id"]
    original = zero_ids[image_id]

    image_path = (
        IMAGE_DIR /
        (image_id + Path(original["filename"]).suffix.lower())
    )

    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    h, w = image.shape[:2]

    label_path = LABEL_DIR / f"{image_id}.txt"

    detections = []

    if label_path.exists():
        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        details = record.get("detections", "").split(" | ")

        for i, line in enumerate(lines):
            values = line.split()

            if len(values) != 5:
                continue

            class_id = int(values[0])
            cx, cy, bw, bh = map(float, values[1:])

            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            name = "Apple" if class_id == 0 else "Orange"

            detail = details[i] if i < len(details) else name

            confidence = "N/A"
            if ":" in detail:
                confidence = detail.rsplit(":", 1)[1]

            detections.append(
                (x1, y1, x2, y2, name, confidence)
            )

    for x1, y1, x2, y2, name, confidence in detections:
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 200, 0),
            3
        )

        text = f"{name} {confidence}"

        cv2.putText(
            image,
            text,
            (max(5, x1), max(25, y1 - 8)),
            FONT,
            0.75,
            (0, 0, 255),
            2
        )

    return image, len(detections)

# ==============================
# 生成分页审核图
# ==============================

total_pages = math.ceil(len(records) / PER_PAGE)

for page_index in range(total_pages):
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

        image, count = draw_review_image(record)

        h, w = image.shape[:2]

        scale = min(
            (TILE_W - 24) / w,
            (TILE_H - 100) / h
        )

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        col = i % COLS
        row = i // COLS

        x0 = col * TILE_W
        y0 = row * TILE_H

        x = x0 + (TILE_W - new_w) // 2
        y = y0 + 70 + (TILE_H - 90 - new_h) // 2

        canvas[
            y:y + new_h,
            x:x + new_w
        ] = resized

        cv2.putText(
            canvas,
            f"{image_id} | Boxes: {count}",
            (x0 + 12, y0 + 35),
            FONT,
            0.9,
            (0, 0, 0),
            2
        )

        cv2.putText(
            canvas,
            record.get("filename", ""),
            (x0 + 12, y0 + 58),
            FONT,
            0.42,
            (70, 70, 70),
            1
        )

    output_path = OUTPUT / (
        f"retry_review_page_{page_index + 1}.jpg"
    )

    cv2.imwrite(str(output_path), canvas)

    print("Saved:", output_path)

print("\n========== REVIEW PAGES COMPLETE ==========")
print("Total pages:", total_pages)
print("Images per page:", PER_PAGE)
print("Output:", OUTPUT)
