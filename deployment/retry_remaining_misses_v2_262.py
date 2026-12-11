


from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\Geek_Project")

MODEL_PATH = (
    ROOT / "runs" / "apple_orange_yolo11n_clean_v2"
    / "weights" / "best.pt"
)

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"

BASE = DATA_ROOT / "candidate_yolo_dataset_v2_262"
SUMMARY = BASE / "candidate_summary.csv"
IMAGE_DIR = BASE / "images" / "train"

OUTPUT_DIR = (
    DATA_ROOT / "reports"
    / "remaining_miss_retry_v2_262_960_conf001"
)

OUTPUT_LABELS = OUTPUT_DIR / "labels"
OUTPUT_PREVIEWS = OUTPUT_DIR / "previews"

IMAGE_SIZE = 960
CONFIDENCE = 0.01
IOU = 0.45

TARGET_IDS = {
    "RF0107",
    "RF0143",
    "RF0197",
    "RF0198",
    "RF0231",
    "RF0233",
    "RF0234",
}

CLASS_NAMES = {
    0: "Apple_Overripe",
    1: "Apple_Ripe",
    2: "Apple_Rotten",
    3: "Apple_Unripe",
    4: "Orange_Overripe",
    5: "Orange_Ripe",
    6: "Orange_Rotten",
    7: "Orange_Unripe",
}


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return image


def main():
    for path in [MODEL_PATH, SUMMARY, IMAGE_DIR]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)
    OUTPUT_PREVIEWS.mkdir(parents=True, exist_ok=True)

    with SUMMARY.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        records = {
            row["image_id"]: row
            for row in csv.DictReader(f)
        }

    missing_ids = TARGET_IDS - set(records)

    if missing_ids:
        raise RuntimeError(
            f"Target IDs missing from summary: {sorted(missing_ids)}"
        )

    print("Loading Clean V2 model...")
    model = YOLO(str(MODEL_PATH))

    summary = []

    print("\n========== HIGH-RESOLUTION RETRY ==========")
    print("Target images:", len(TARGET_IDS))
    print("Image size:", IMAGE_SIZE)
    print("Confidence:", CONFIDENCE)
    print("IoU:", IOU)
    print("Augment:", True)

    for index, image_id in enumerate(sorted(TARGET_IDS), start=1):
        record = records[image_id]

        image_path = (
            IMAGE_DIR /
            (image_id + Path(record["filename"]).suffix.lower())
        )

        image = read_image(image_path)
        height, width = image.shape[:2]

        print(
            f"\n[{index}/{len(TARGET_IDS)}] "
            f"Processing {image_id}: {width}x{height}"
        )

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU,
            augment=True,
            max_det=100,
            verbose=False,
        )[0]

        two_class_lines = []
        details = []
        preview = image.copy()

        class_counts = {}

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

                if class_id not in CLASS_NAMES:
                    continue

                if class_id in (0, 1, 2, 3):
                    new_class = 0
                    new_name = "Apple"
                else:
                    new_class = 1
                    new_name = "Orange"

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy().tolist()
                )

                x1 = max(0.0, min(float(width), x1))
                x2 = max(0.0, min(float(width), x2))
                y1 = max(0.0, min(float(height), y1))
                y2 = max(0.0, min(float(height), y2))

                if x2 <= x1 or y2 <= y1:
                    continue

                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height
                box_w = (x2 - x1) / width
                box_h = (y2 - y1) / height

                two_class_lines.append(
                    f"{new_class} "
                    f"{center_x:.6f} "
                    f"{center_y:.6f} "
                    f"{box_w:.6f} "
                    f"{box_h:.6f}"
                )

                original_name = CLASS_NAMES[class_id]

                details.append(
                    f"{original_name}->{new_name}:{confidence:.4f}"
                )

                class_counts[new_name] = (
                    class_counts.get(new_name, 0) + 1
                )

                cv2.rectangle(
                    preview,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 200, 0),
                    3,
                )

                cv2.putText(
                    preview,
                    f"{original_name} {confidence:.3f}",
                    (int(x1), max(25, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )

        label_path = OUTPUT_LABELS / f"{image_id}.txt"

        label_path.write_text(
            "\n".join(two_class_lines),
            encoding="utf-8"
        )

        preview_path = (
            OUTPUT_PREVIEWS / f"{image_id}_retry.jpg"
        )

        if not cv2.imwrite(str(preview_path), preview):
            raise RuntimeError(
                f"Failed to save preview: {preview_path}"
            )

        summary.append({
            "image_id": image_id,
            "filename": record["filename"],
            "width": width,
            "height": height,
            "detection_count": len(two_class_lines),
            "apple_count": class_counts.get("Apple", 0),
            "orange_count": class_counts.get("Orange", 0),
            "detections": " | ".join(details),
            "label_path": str(label_path),
            "preview_path": str(preview_path),
        })

        print("Detections:", len(two_class_lines))
        print("Classes:", class_counts)
        print("Preview:", preview_path)

    summary_path = OUTPUT_DIR / "retry_summary.csv"

    with summary_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "filename",
                "width",
                "height",
                "detection_count",
                "apple_count",
                "orange_count",
                "detections",
                "label_path",
                "preview_path",
            ],
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n========== HIGH-RESOLUTION RETRY COMPLETE ==========")
    print("Images processed:", len(summary))
    print(
        "Total detections:",
        sum(r["detection_count"] for r in summary)
    )
    print(
        "Apple boxes:",
        sum(r["apple_count"] for r in summary)
    )
    print(
        "Orange boxes:",
        sum(r["orange_count"] for r in summary)
    )
    print("Summary:", summary_path)
    print("Labels:", OUTPUT_LABELS)
    print("Previews:", OUTPUT_PREVIEWS)
    print("Original candidate labels were not modified.")


if __name__ == "__main__":
    main()
