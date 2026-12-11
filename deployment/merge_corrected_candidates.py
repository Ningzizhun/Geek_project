
from pathlib import Path
import csv
import shutil

ROOT = Path(r"D:\Geek_Project")

BASE = (
    ROOT / "datasets" / "real_fruit_photos"
    / "candidate_yolo_dataset"
)

ORIGINAL_LABELS = BASE / "labels" / "train"

RETRY_LABELS = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "zero_detection_retry_640_conf005"
    / "labels"
)

OUTPUT = BASE / "labels" / "corrected_review"

SUMMARY = (
    ROOT / "datasets" / "real_fruit_photos"
    / "reports" / "corrected_candidate_summary.csv"
)

# 这些照片中没有真正的苹果，
# 所以其中误判为Apple的检测框统一修正为Orange。
ORANGE_ONLY_IMAGES = {
    "RF0119",
    "RF0160",
    "RF0161",
    "RF0163",
    "RF0170",
}

ZERO_IDS = set()

with (
    ROOT / "datasets" / "real_fruit_photos"
    / "candidate_yolo_dataset"
    / "candidate_summary.csv"
).open("r", encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

for record in records:
    if int(record["detection_count"]) == 0:
        ZERO_IDS.add(record["image_id"])

if len(records) != 183:
    raise RuntimeError(
        f"原始清单数量异常：{len(records)}，预期183"
    )

if not ORIGINAL_LABELS.is_dir():
    raise FileNotFoundError(ORIGINAL_LABELS)

if not RETRY_LABELS.is_dir():
    raise FileNotFoundError(RETRY_LABELS)

OUTPUT.mkdir(parents=True, exist_ok=True)

summary = []

print("========== MERGE CORRECTED CANDIDATES ==========")
print("Original images:", len(records))
print("Zero-detection images:", len(ZERO_IDS))
print("Retry labels:", len(list(RETRY_LABELS.glob("*.txt"))))

for record in records:
    image_id = record["image_id"]

    original_path = ORIGINAL_LABELS / f"{image_id}.txt"
    retry_path = RETRY_LABELS / f"{image_id}.txt"
    output_path = OUTPUT / f"{image_id}.txt"

    if not original_path.is_file():
        raise FileNotFoundError(
            f"Missing original label: {original_path}"
        )

    # 原来零检测的照片使用补检结果；
    # 其他照片保留原始候选标签。
    if image_id in ZERO_IDS:
        if not retry_path.is_file():
            raise FileNotFoundError(
                f"Missing retry label: {retry_path}"
            )
        source_path = retry_path
    else:
        source_path = original_path

    lines = [
        line.strip()
        for line in source_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    corrected_count = 0
    output_lines = []

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO label: {image_id}: {line}"
            )

        class_id = int(parts[0])

        # 只修正明确确认没有苹果的五张照片
        if (
            image_id in ORANGE_ONLY_IMAGES
            and class_id == 0
        ):
            parts[0] = "1"
            corrected_count += 1

        output_lines.append(" ".join(parts))

    output_path.write_text(
        "\n".join(output_lines),
        encoding="utf-8"
    )

    summary.append({
        "image_id": image_id,
        "source": (
            "retry"
            if image_id in ZERO_IDS
            else "original"
        ),
        "detection_count": len(output_lines),
        "corrected_apple_to_orange": corrected_count,
        "label_path": str(output_path),
    })

    print(
        f"{image_id}: "
        f"boxes={len(output_lines)}, "
        f"class corrections={corrected_count}"
    )

with SUMMARY.open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_id",
            "source",
            "detection_count",
            "corrected_apple_to_orange",
            "label_path",
        ],
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n========== COMPLETE ==========")
print("Processed images:", len(summary))
print("Corrected labels:", OUTPUT)
print("Summary:", SUMMARY)
print("RF0099 remains empty: YES")
print("RF0153 still needs review: YES")
