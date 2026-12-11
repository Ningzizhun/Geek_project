
from pathlib import Path
import csv
import random
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(r"D:\Geek_Project")

MANIFEST = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "real_photo_manifest.csv"
)

WEIGHTS = (
    ROOT / "runs" / "apple_orange_yolo11n_clean_v2"
    / "weights" / "best.pt"
)

OUTPUT = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "model_assisted_preview"
)

SAMPLE_COUNT = 12
RANDOM_SEED = 42
CONFIDENCE = 0.25

OUTPUT.mkdir(parents=True, exist_ok=True)

# 读取去重后的照片清单
with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

records = [
    r for r in records
    if r.get("image_status") == "OK"
    and Path(r["representative_path"]).is_file()
]

if len(records) < SAMPLE_COUNT:
    raise RuntimeError(
        f"可用照片不足：{len(records)}"
    )

random.seed(RANDOM_SEED)
samples = random.sample(records, SAMPLE_COUNT)

# 加载模型
model = YOLO(str(WEIGHTS))

summary = []

print("========== MODEL ASSISTED TEST ==========")
print("Available images:", len(records))
print("Sample images:", len(samples))
print("Confidence:", CONFIDENCE)

for index, record in enumerate(samples, start=1):
    image_path = Path(record["representative_path"])

    # 兼容中文文件名
    image_data = np.fromfile(
        str(image_path), dtype=np.uint8
    )
    image = cv2.imdecode(
        image_data, cv2.IMREAD_COLOR
    )

    if image is None:
        print("READ ERROR:", image_path)
        continue

    result = model.predict(
        source=image,
        imgsz=320,
        conf=CONFIDENCE,
        iou=0.45,
        verbose=False
    )[0]

    counts = {}
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = model.names[class_id]

            counts[class_name] = (
                counts.get(class_name, 0) + 1
            )

            detections.append(
                f"{class_name}:{confidence:.3f}"
            )

    # 保存带检测框的预览图
    annotated = result.plot()

    output_path = OUTPUT / (
        f"{record['image_id']}_prediction.jpg"
    )

    if not cv2.imwrite(str(output_path), annotated):
        print("SAVE ERROR:", output_path)
        continue

    summary.append({
        "image_id": record["image_id"],
        "filename": record["filename"],
        "detection_count": len(detections),
        "detections": " | ".join(detections),
        "output_path": str(output_path)
    })

    print(
        f"[{index}/{SAMPLE_COUNT}] "
        f"{record['image_id']} "
        f"Detections={len(detections)} "
        f"{counts}"
    )

# 保存检测汇总
summary_path = OUTPUT / "prediction_summary.csv"

with summary_path.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_id",
            "filename",
            "detection_count",
            "detections",
            "output_path"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n========== TEST COMPLETE ==========")
print("Processed images:", len(summary))
print("Preview directory:", OUTPUT)
print("Summary:", summary_path)
