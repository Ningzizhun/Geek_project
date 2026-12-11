
from pathlib import Path
import csv
import re
import cv2
import numpy as np

ROOT = Path(r"D:\Geek_Project")

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"
BASE = DATA_ROOT / "candidate_yolo_dataset_v2_262"

SUMMARY_CSV = BASE / "candidate_summary.csv"
LABEL_DIR = BASE / "labels" / "train"

OUTPUT_DIR = (
    DATA_ROOT / "reports"
    / "low_confidence_review_v2_262"
)

CONF_THRESHOLD = 0.50

# 每页总览显示 12 张图片
PAGE_SIZE = 12
COLUMNS = 3
CELL_WIDTH = 480
CELL_HEIGHT = 380

DETECTION_PATTERN = re.compile(
    r"([^|:]+)->(Apple|Orange):([0-9.]+)"
)


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return image


def read_label_boxes(path):
    boxes = []

    if not path.exists():
        return boxes

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            try:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
            except ValueError:
                continue

            if class_id not in (0, 1):
                continue

            if not all(
                0 <= value <= 1
                for value in (cx, cy, w, h)
            ):
                continue

            if w <= 0 or h <= 0:
                continue

            boxes.append({
                "class_id": class_id,
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
            })

    return boxes


def parse_detections(text):
    detections = []

    for match in DETECTION_PATTERN.finditer(text or ""):
        class_name = match.group(1).strip()
        fruit = match.group(2).strip()
        confidence = float(match.group(3))

        detections.append({
            "class_name": class_name,
            "fruit": fruit,
            "confidence": confidence,
        })

    return detections


def draw_boxes(image, boxes, detections):
    height, width = image.shape[:2]

    for index, box in enumerate(boxes):
        if index >= len(detections):
            print(
                "WARNING: Missing detection metadata at box",
                index + 1,
            )
            continue

        det = detections[index]

        x1 = int((box["cx"] - box["w"] / 2) * width)
        y1 = int((box["cy"] - box["h"] / 2) * height)
        x2 = int((box["cx"] + box["w"] / 2) * width)
        y2 = int((box["cy"] + box["h"] / 2) * height)

        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        confidence = det["confidence"]

        # 红色：低于阈值；绿色：达到或超过阈值
        color = (
            (0, 0, 255)
            if confidence < CONF_THRESHOLD
            else (0, 200, 0)
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            3,
        )

        label = (
            f"{det['class_name']} "
            f"{confidence:.4f}"
        )

        text_y = max(25, y1 - 8)

        cv2.putText(
            image,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            color,
            2,
        )

    return image


def create_contact_sheet(items, page_number):
    rows = (len(items) + COLUMNS - 1) // COLUMNS

    sheet = np.full(
        (rows * CELL_HEIGHT, COLUMNS * CELL_WIDTH, 3),
        245,
        dtype=np.uint8,
    )

    for index, item in enumerate(items):
        row = index // COLUMNS
        col = index % COLUMNS

        image = item["image"]

        scale = min(
            (CELL_WIDTH - 12) / image.shape[1],
            (CELL_HEIGHT - 42) / image.shape[0],
        )

        tile = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        x = col * CELL_WIDTH + 6
        y = row * CELL_HEIGHT + 34

        tile_h, tile_w = tile.shape[:2]

        sheet[
            y:y + tile_h,
            x:x + tile_w
        ] = tile

        title = (
            f"{item['image_id']} "
            f"low:{item['low_count']}/"
            f"total:{item['total_count']}"
        )

        cv2.putText(
            sheet,
            title,
            (x + 5, row * CELL_HEIGHT + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2,
        )

    output_path = (
        OUTPUT_DIR
        / f"low_confidence_contact_page_{page_number:02d}.jpg"
    )

    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Cannot save: {output_path}")

    print("Contact sheet saved:", output_path)


def main():
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(SUMMARY_CSV)

    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(LABEL_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with SUMMARY_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        records = list(csv.DictReader(file))

    selected = []

    for record in records:
        image_id = record["image_id"]

        detections = parse_detections(
            record.get("detections", "")
        )

        low_count = sum(
            det["confidence"] < CONF_THRESHOLD
            for det in detections
        )

        if low_count == 0:
            continue

        boxes = read_label_boxes(
            LABEL_DIR / f"{image_id}.txt"
        )

        if len(boxes) != len(detections):
            print(
                "WARNING: Box count mismatch:",
                image_id,
                "boxes =", len(boxes),
                "detections =", len(detections),
            )

        image_path = Path(record["image_path"])

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        image = read_image(image_path)

        preview = draw_boxes(
            image.copy(),
            boxes,
            detections,
        )

        output_path = (
            OUTPUT_DIR
            / f"{image_id}_low_confidence.jpg"
        )

        if not cv2.imwrite(str(output_path), preview):
            raise RuntimeError(f"Cannot save: {output_path}")

        selected.append({
            "image_id": image_id,
            "image": preview,
            "low_count": low_count,
            "total_count": len(detections),
        })

    # 生成审核清单
    report_path = OUTPUT_DIR / "low_confidence_image_list.csv"

    with report_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_id",
            "low_confidence_count",
            "total_detection_count",
        ])

        for item in selected:
            writer.writerow([
                item["image_id"],
                item["low_count"],
                item["total_count"],
            ])

    # 分页生成总览
    for start in range(0, len(selected), PAGE_SIZE):
        page_items = selected[start:start + PAGE_SIZE]

        page_number = start // PAGE_SIZE + 1

        create_contact_sheet(
            page_items,
            page_number,
        )

    print("\n========== COMPLETE ==========")
    print("Total source images:", len(records))
    print("Images requiring review:", len(selected))
    print(
        "Total low-confidence detections:",
        sum(item["low_count"] for item in selected),
    )
    print("Output directory:", OUTPUT_DIR)
    print("Image list:", report_path)
    print("Original images and labels were not modified.")


if __name__ == "__main__":
    main()
