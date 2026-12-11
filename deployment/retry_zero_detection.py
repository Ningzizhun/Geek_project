
from pathlib import Path
import csv
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\Geek_Project")

BASE = (
    ROOT / "datasets" / "real_fruit_photos"
    / "candidate_yolo_dataset"
)

SUMMARY = BASE / "candidate_summary.csv"

WEIGHTS = (
    ROOT / "runs" / "apple_orange_yolo11n_clean_v2"
    / "weights" / "best.pt"
)

OUTPUT = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "zero_detection_retry_640_conf005"
)

IMAGE_DIR = BASE / "images" / "train"
PREVIEW_DIR = OUTPUT / "previews"
LABEL_DIR = OUTPUT / "labels"

CONFIDENCE = 0.05
IMAGE_SIZE = 640

PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)

with SUMMARY.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

records = [
    r for r in records
    if int(r["detection_count"]) == 0
]

model = YOLO(str(WEIGHTS))

results_summary = []

print("========== ZERO DETECTION RETRY ==========")
print("Images:", len(records))
print("Image size:", IMAGE_SIZE)
print("Confidence:", CONFIDENCE)

for index, record in enumerate(records, start=1):
    image_id = record["image_id"]
    image_path = (
        IMAGE_DIR /
        (image_id + Path(record["filename"]).suffix.lower())
    )

    image_data = np.fromfile(
        str(image_path), dtype=np.uint8
    )
    image = cv2.imdecode(
        image_data, cv2.IMREAD_COLOR
    )

    if image is None:
        print("READ ERROR:", image_id)
        continue

    result = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=0.45,
        max_det=100,
        verbose=False
    )[0]

    lines = []
    details = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            if class_id in (0, 1, 2, 3):
                new_class = 0
                new_name = "Apple"
            elif class_id in (4, 5, 6, 7):
                new_class = 1
                new_name = "Orange"
            else:
                continue

            x, y, w, h = box.xywhn[0].cpu().tolist()

            lines.append(
                f"{new_class} "
                f"{x:.6f} {y:.6f} "
                f"{w:.6f} {h:.6f}"
            )

            details.append(
                f"{model.names[class_id]}"
                f"->{new_name}:{confidence:.4f}"
            )

    label_path = LABEL_DIR / f"{image_id}.txt"
    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    preview_path = PREVIEW_DIR / f"{image_id}.jpg"
    annotated = result.plot()
    cv2.imwrite(str(preview_path), annotated)

    results_summary.append({
        "image_id": image_id,
        "detection_count": len(lines),
        "detections": " | ".join(details),
        "label_path": str(label_path),
        "preview_path": str(preview_path)
    })

    print(
        f"[{index}/{len(records)}] "
        f"{image_id} Detections={len(lines)}"
    )

summary_path = OUTPUT / "retry_summary.csv"

with summary_path.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_id",
            "detection_count",
            "detections",
            "label_path",
            "preview_path"
        ]
    )
    writer.writeheader()
    writer.writerows(results_summary)

print("\n========== RETRY COMPLETE ==========")
print("Processed:", len(results_summary))
print("Summary:", summary_path)
print("Previews:", PREVIEW_DIR)
print("Labels:", LABEL_DIR)
