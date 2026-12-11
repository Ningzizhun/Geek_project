
from pathlib import Path
import csv
import shutil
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
    / "candidate_yolo_dataset_v2_262"
)

IMAGE_DIR = OUTPUT / "images" / "train"
LABEL_DIR = OUTPUT / "labels" / "train"
PREVIEW_DIR = OUTPUT / "previews"

CONFIDENCE = 0.25
IMAGE_SIZE = 320

for folder in [IMAGE_DIR, LABEL_DIR, PREVIEW_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# 璇诲彇娓呭崟
with MANIFEST.open(
    "r", encoding="utf-8-sig", newline=""
) as f:
    records = list(csv.DictReader(f))

records = [
    r for r in records
    if r.get("image_status") == "OK"
    and Path(r["representative_path"]).is_file()
]

if not records:
    raise RuntimeError("娌℃湁鎵惧埌鍙敤鐓х墖")

model = YOLO(str(WEIGHTS))

# Clean V2绫诲埆鏄犲皠锛?-3鑻规灉锛?-7姗欏瓙
def convert_class(class_id):
    if class_id in (0, 1, 2, 3):
        return 0, "Apple"
    if class_id in (4, 5, 6, 7):
        return 1, "Orange"
    return None, "Unknown"

summary = []

print("========== BATCH PRE-ANNOTATION ==========")
print("Images:", len(records))
print("Confidence:", CONFIDENCE)

for index, record in enumerate(records, start=1):
    source_path = Path(record["representative_path"])
    image_id = record["image_id"]

    image_data = np.fromfile(
        str(source_path), dtype=np.uint8
    )
    image = cv2.imdecode(
        image_data, cv2.IMREAD_COLOR
    )

    if image is None:
        print(f"[{index}/{len(records)}] READ ERROR: {image_id}")
        continue

    result = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=0.45,
        verbose=False
    )[0]

    image_name = image_id + source_path.suffix.lower()
    image_output = IMAGE_DIR / image_name
    label_output = LABEL_DIR / (image_id + ".txt")
    preview_output = PREVIEW_DIR / (image_id + ".jpg")

    # 澶嶅埗鍘熷鍥剧墖锛屼笉淇敼鍥惧儚鍐呭
    shutil.copy2(source_path, image_output)

    yolo_lines = []
    detection_details = []

    if result.boxes is not None:
        for box in result.boxes:
            original_class = int(box.cls.item())
            confidence = float(box.conf.item())

            new_class, new_name = convert_class(
                original_class
            )

            if new_class is None:
                continue

            # YOLO褰掍竴鍖栧潗鏍囷細x_center y_center width height
            x, y, w, h = (
                box.xywhn[0].cpu().tolist()
            )

            yolo_lines.append(
                f"{new_class} "
                f"{x:.6f} {y:.6f} "
                f"{w:.6f} {h:.6f}"
            )

            detection_details.append(
                f"{model.names[original_class]}"
                f"->{new_name}:{confidence:.4f}"
            )

    # 姣忓紶鍥剧墖閮界敓鎴愭爣绛炬枃浠?
    label_output.write_text(
        "\n".join(yolo_lines),
        encoding="utf-8"
    )

    # 淇濆瓨甯︽娴嬫鐨勯瑙堝浘
    annotated = result.plot()
    if not cv2.imwrite(str(preview_output), annotated):
        print("PREVIEW SAVE ERROR:", image_id)

    summary.append({
        "image_id": image_id,
        "filename": source_path.name,
        "detection_count": len(yolo_lines),
        "detections": " | ".join(detection_details),
        "image_path": str(image_output),
        "label_path": str(label_output)
    })

    print(
        f"[{index}/{len(records)}] "
        f"{image_id} "
        f"Detections={len(yolo_lines)}"
    )

# 淇濆瓨鎵归噺妫€娴嬫眹鎬?
summary_path = OUTPUT / "candidate_summary.csv"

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
            "image_path",
            "label_path"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

# 淇濆瓨涓ょ被鏁版嵁闆嗛厤缃?
yaml_path = OUTPUT / "data.yaml"

yaml_path.write_text(
    "path: " + str(OUTPUT).replace("\\", "/") + "\n"
    "train: images/train\n"
    "val: images/train\n"
    "names:\n"
    "  0: Apple\n"
    "  1: Orange\n",
    encoding="utf-8"
)

print("\n========== COMPLETE ==========")
print("Processed:", len(summary))
print("Images:", IMAGE_DIR)
print("Labels:", LABEL_DIR)
print("Previews:", PREVIEW_DIR)
print("Summary:", summary_path)
print("YAML:", yaml_path)

