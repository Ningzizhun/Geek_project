
from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(r"D:\Geek_Project")

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"

MANIFEST = DATA_ROOT / "reports" / "real_photo_manifest.csv"

BEFORE_DIR = (
    DATA_ROOT / "reports"
    / "zero_detection_retry_640_conf005"
    / "labels"
)

AFTER_DIR = (
    DATA_ROOT / "candidate_yolo_dataset"
    / "labels" / "corrected_review"
)

OUTPUT_DIR = DATA_ROOT / "reports" / "class_correction_review"

TARGET_IDS = [
    "RF0119",
    "RF0160",
    "RF0161",
    "RF0163",
    "RF0170",
]

CLASS_NAMES = {
    0: "Apple",
    1: "Orange",
}


def read_labels(path):
    boxes = []

    if not path.exists():
        raise FileNotFoundError(path)

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(f"Invalid label: {path}: {line}")

        class_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])

        boxes.append((class_id, x, y, w, h))

    return boxes


def draw_boxes(image, labels):
    result = image.copy()
    height, width = result.shape[:2]

    for class_id, x, y, w, h in labels:
        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        color = (0, 165, 255) if class_id == 0 else (0, 200, 0)

        cv2.rectangle(result, (x1, y1), (x2, y2), color, 3)

        name = CLASS_NAMES.get(class_id, f"Unknown_{class_id}")
        cv2.putText(
            result,
            name,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

    return result


with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    records = {
        row["image_id"]: row
        for row in csv.DictReader(f)
    }

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

review_images = []

for image_id in TARGET_IDS:
    if image_id not in records:
        raise KeyError(f"Missing manifest record: {image_id}")

    image_path = Path(records[image_id]["representative_path"])

    image = cv2.imdecode(
    np.fromfile(str(image_path), dtype=np.uint8),
    cv2.IMREAD_COLOR
         )
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    before_labels = read_labels(BEFORE_DIR / f"{image_id}.txt")
    after_labels = read_labels(AFTER_DIR / f"{image_id}.txt")

    before_image = draw_boxes(image, before_labels)
    after_image = draw_boxes(image, after_labels)

    before_count = len(before_labels)
    after_count = len(after_labels)

    left_title = (
        f"{image_id} BEFORE - {before_count} boxes"
    )
    right_title = (
        f"{image_id} AFTER - {after_count} boxes"
    )

    title_height = 45

    left_panel = np.full(
        (image.shape[0] + title_height, image.shape[1], 3),
        255,
        dtype=np.uint8,
    )
    right_panel = left_panel.copy()

    cv2.putText(
        left_panel,
        left_title,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    cv2.putText(
        right_panel,
        right_title,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    left_panel[title_height:, :] = before_image
    right_panel[title_height:, :] = after_image

    comparison = np.hstack([left_panel, right_panel])

    output_path = OUTPUT_DIR / f"{image_id}_comparison.jpg"

    if not cv2.imwrite(str(output_path), comparison):
        raise RuntimeError(f"Failed to save: {output_path}")

    review_images.append(comparison)

    print(
        f"{image_id}: before={before_count}, after={after_count}, "
        f"saved={output_path}"
    )

# 生成总览图
max_width = 1600
resized_rows = []

for image in review_images:
    scale = min(1.0, max_width / image.shape[1])
    new_size = (
        int(image.shape[1] * scale),
        int(image.shape[0] * scale),
    )
    resized_rows.append(cv2.resize(image, new_size))

sheet_width = max(img.shape[1] for img in resized_rows)
sheet_rows = []

for image in resized_rows:
    if image.shape[1] < sheet_width:
        canvas = np.full(
            (image.shape[0], sheet_width, 3),
            255,
            dtype=np.uint8,
        )
        canvas[:, :image.shape[1]] = image
        image = canvas

    sheet_rows.append(image)

sheet = np.vstack(sheet_rows)

sheet_path = OUTPUT_DIR / "all_five_comparisons.jpg"

if not cv2.imwrite(str(sheet_path), sheet):
    raise RuntimeError(f"Failed to save: {sheet_path}")

print("\n========== COMPLETE ==========")
print("Images reviewed:", len(review_images))
print("Output directory:", OUTPUT_DIR)
print("Overview:", sheet_path)
