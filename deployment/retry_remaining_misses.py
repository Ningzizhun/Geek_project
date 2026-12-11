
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

MANIFEST = DATA_ROOT / "reports" / "real_photo_manifest.csv"

OUTPUT_DIR = (
    DATA_ROOT / "reports" / "remaining_miss_retry"
)

IMAGE_SIZE = 960
CONFIDENCE = 0.01
IOU = 0.45

TARGET_IDS = {"RF0099", "RF0153"}

OUTPUT_LABELS = OUTPUT_DIR / "labels"
OUTPUT_PREVIEWS = OUTPUT_DIR / "previews"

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
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return image


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)
    OUTPUT_PREVIEWS.mkdir(parents=True, exist_ok=True)

    with MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        records = {
            row["image_id"]: row
            for row in csv.DictReader(f)
        }

    if not TARGET_IDS.issubset(records):
        raise RuntimeError("Target image IDs missing from manifest")

    print("Loading Clean V2 model...")
    model = YOLO(str(MODEL_PATH))

    summary = []

    for image_id in sorted(TARGET_IDS):
        image_path = Path(
            records[image_id]["representative_path"]
        )

        image = read_image(image_path)
        height, width = image.shape[:2]

        print(f"\nProcessing {image_id}: {width}x{height}")

        # 普通推理 + 水平翻转TTA
        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=IOU,
            augment=True,
            verbose=False,
        )

        result = results[0]
        labels = []
        preview = image.copy()

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = float(box.conf.item())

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

                labels.append(
                    (
                        class_id,
                        center_x,
                        center_y,
                        box_w,
                        box_h,
                    )
                )

                name = CLASS_NAMES.get(
                    class_id, f"Unknown_{class_id}"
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
                    f"{name} {confidence:.2f}",
                    (int(x1), max(25, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 200, 0),
                    2,
                )

        label_path = OUTPUT_LABELS / f"{image_id}.txt"

        with label_path.open(
            "w", encoding="utf-8"
        ) as f:
            for label in labels:
                f.write(
                    f"{label[0]} "
                    f"{label[1]:.6f} "
                    f"{label[2]:.6f} "
                    f"{label[3]:.6f} "
                    f"{label[4]:.6f}\n"
                )

        preview_path = (
            OUTPUT_PREVIEWS / f"{image_id}_retry.jpg"
        )

        if not cv2.imwrite(str(preview_path), preview):
            raise RuntimeError(
                f"Failed to save preview: {preview_path}"
            )

        class_counts = {}

        for label in labels:
            class_name = CLASS_NAMES.get(
                label[0], f"Unknown_{label[0]}"
            )
            class_counts[class_name] = (
                class_counts.get(class_name, 0) + 1
            )

        summary.append({
            "image_id": image_id,
            "width": width,
            "height": height,
            "detection_count": len(labels),
            "class_counts": str(class_counts),
            "label_path": str(label_path),
            "preview_path": str(preview_path),
        })

        print("Detections:", len(labels))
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
                "width",
                "height",
                "detection_count",
                "class_counts",
                "label_path",
                "preview_path",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\n========== COMPLETE ==========")
    print("Images processed:", len(summary))
    print("Summary:", summary_path)
    print("Labels:", OUTPUT_LABELS)
    print("Previews:", OUTPUT_PREVIEWS)
    print("Original and corrected labels were not modified.")


if __name__ == "__main__":
    main()
