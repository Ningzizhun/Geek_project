


from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(r"D:\Geek_Project")

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"
BASE = DATA_ROOT / "candidate_yolo_dataset_v2_262"

QUALITY_CSV = (
    DATA_ROOT / "reports"
    / "candidate_label_quality_v2_262"
    / "image_quality_summary.csv"
)

OUTPUT_DIR = (
    DATA_ROOT / "reports"
    / "duplicate_risk_visual_review_v2_262"
)

SOURCES = {
    "320": {
        "label_dir": BASE / "labels" / "train",
        "color": (255, 120, 0),
    },
    "640": {
        "label_dir": (
            DATA_ROOT / "reports"
            / "zero_detection_retry_v2_262_640_conf005"
            / "labels"
        ),
        "color": (0, 200, 0),
    },
    "960": {
        "label_dir": (
            DATA_ROOT / "reports"
            / "remaining_miss_retry_v2_262_960_conf001"
            / "labels"
        ),
        "color": (0, 0, 255),
    },
}

TARGET_IDS = [
    "RF0107", "RF0144", "RF0162", "RF0172",
    "RF0181", "RF0191", "RF0197", "RF0200",
    "RF0202", "RF0207", "RF0231", "RF0234",
]

CLASS_NAMES = {
    0: "Apple",
    1: "Orange",
}


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return image


def read_labels(path):
    detections = []

    if not path.exists():
        return detections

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

            if class_id not in CLASS_NAMES:
                continue

            if not all(0 <= value <= 1 for value in (cx, cy, w, h)):
                continue

            if w <= 0 or h <= 0:
                continue

            detections.append({
                "class_id": class_id,
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
            })

    return detections


def draw_detections(image, detections, color, source_name):
    height, width = image.shape[:2]

    for index, det in enumerate(detections, start=1):
        x1 = int((det["cx"] - det["w"] / 2) * width)
        y1 = int((det["cy"] - det["h"] / 2) * height)
        x2 = int((det["cx"] + det["w"] / 2) * width)
        y2 = int((det["cy"] + det["h"] / 2) * height)

        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            3,
        )

        label = (
            f"{source_name}-{index} "
            f"{CLASS_NAMES[det['class_id']]}"
        )

        cv2.putText(
            image,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    return image


def main():
    if not QUALITY_CSV.exists():
        raise FileNotFoundError(QUALITY_CSV)

    for source in SOURCES.values():
        if not source["label_dir"].is_dir():
            raise FileNotFoundError(source["label_dir"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with QUALITY_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        risk_records = {
            row["image_id"]: row
            for row in csv.DictReader(file)
        }

    missing = [
        image_id for image_id in TARGET_IDS
        if image_id not in risk_records
    ]

    if missing:
        raise RuntimeError(f"Missing risk records: {missing}")

    with (BASE / "candidate_summary.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        image_records = {
            row["image_id"]: row
            for row in csv.DictReader(file)
        }

    missing = [
        image_id for image_id in TARGET_IDS
        if image_id not in image_records
    ]

    if missing:
        raise RuntimeError(f"Missing image records: {missing}")

    contact_items = []

    print("========== VISUAL REVIEW ==========")

    for image_id in TARGET_IDS:
        record = image_records[image_id]
        image_path = Path(record["image_path"])

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        image = read_image(image_path)
        preview = image.copy()

        counts = {}

        for source_id, source in SOURCES.items():
            label_path = source["label_dir"] / f"{image_id}.txt"
            detections = read_labels(label_path)
            counts[source_id] = len(detections)

            preview = draw_detections(
                preview,
                detections,
                source["color"],
                source_id,
            )

        height, width = preview.shape[:2]

        title = (
            f"{image_id} | "
            f"320:{counts['320']} "
            f"640:{counts['640']} "
            f"960:{counts['960']}"
        )

        cv2.rectangle(
            preview,
            (0, 0),
            (width, 45),
            (30, 30, 30),
            -1,
        )

        cv2.putText(
            preview,
            title,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )

        output_path = OUTPUT_DIR / f"{image_id}_comparison.jpg"

        if not cv2.imwrite(str(output_path), preview):
            raise RuntimeError(f"Save failed: {output_path}")

        contact_items.append((image_id, preview))

        print(
            f"{image_id}: "
            f"320={counts['320']}, "
            f"640={counts['640']}, "
            f"960={counts['960']}"
        )

    cell_width = 480
    cell_height = 380
    columns = 3
    rows = 4

    contact_sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        245,
        dtype=np.uint8,
    )

    for index, (image_id, preview) in enumerate(contact_items):
        row = index // columns
        col = index % columns

        scale = min(
            (cell_width - 12) / preview.shape[1],
            (cell_height - 42) / preview.shape[0],
        )

        tile = cv2.resize(
            preview,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        x = col * cell_width + 6
        y = row * cell_height + 34

        tile_h, tile_w = tile.shape[:2]

        contact_sheet[
            y:y + tile_h,
            x:x + tile_w
        ] = tile

        cv2.putText(
            contact_sheet,
            image_id,
            (x + 5, row * cell_height + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
        )

    contact_path = OUTPUT_DIR / "duplicate_risk_contact_sheet.jpg"

    if not cv2.imwrite(str(contact_path), contact_sheet):
        raise RuntimeError(f"Save failed: {contact_path}")

    print("\n========== COMPLETE ==========")
    print("Images generated:", len(contact_items))
    print("Output directory:", OUTPUT_DIR)
    print("Contact sheet:", contact_path)
    print("Original images and labels were not modified.")


if __name__ == "__main__":
    main()
