
from pathlib import Path
import csv
import shutil

ROOT = Path(r"D:\Geek_Project")

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"

SOURCE_DIR = (
    DATA_ROOT / "candidate_yolo_dataset"
    / "labels" / "corrected_review"
)

RETRY_DIR = (
    DATA_ROOT / "reports" / "remaining_miss_retry"
    / "labels"
)

OUTPUT_DIR = (
    DATA_ROOT / "candidate_yolo_dataset"
    / "labels" / "final_candidate_review"
)

SOURCE_SUMMARY = (
    DATA_ROOT / "reports"
    / "corrected_candidate_summary.csv"
)

OUTPUT_SUMMARY = (
    DATA_ROOT / "reports"
    / "final_candidate_summary.csv"
)

REPLACE_IDS = {"RF0099", "RF0153"}
EXPECTED_IMAGES = 183


def count_boxes(path):
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid label: {path}: {line}")

        class_id = int(parts[0])
        if not 0 <= class_id <= 7:
            raise ValueError(
                f"Unexpected class ID in {path}: {class_id}"
            )

    return len(lines)


def main():
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(SOURCE_DIR)

    if not RETRY_DIR.is_dir():
        raise FileNotFoundError(RETRY_DIR)

    if not SOURCE_SUMMARY.is_file():
        raise FileNotFoundError(SOURCE_SUMMARY)

    with SOURCE_SUMMARY.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        records = list(csv.DictReader(f))

    if len(records) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} records, got {len(records)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 先复制183张已有修正版标签，不修改源目录
    for record in records:
        image_id = record["image_id"]
        source = SOURCE_DIR / f"{image_id}.txt"
        target = OUTPUT_DIR / f"{image_id}.txt"

        if not source.is_file():
            raise FileNotFoundError(source)

        shutil.copy2(source, target)

    # 用最新人工确认的补检结果替换两张照片的旧标签
    for image_id in sorted(REPLACE_IDS):
        retry_path = RETRY_DIR / f"{image_id}.txt"
        target_path = OUTPUT_DIR / f"{image_id}.txt"

        if not retry_path.is_file():
            raise FileNotFoundError(retry_path)

        shutil.copy2(retry_path, target_path)

    # 更新独立汇总表
    output_records = []

    for record in records:
        row = dict(record)
        image_id = row["image_id"]

        if image_id in REPLACE_IDS:
            row["source"] = "remaining_miss_retry_960_tta"
            row["detection_count"] = str(
                count_boxes(OUTPUT_DIR / f"{image_id}.txt")
            )

        output_records.append(row)

    with OUTPUT_SUMMARY.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(output_records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(output_records)

    # 完整性检查
    output_files = list(OUTPUT_DIR.glob("*.txt"))

    if len(output_files) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Output label count error: {len(output_files)}"
        )

    total_boxes = sum(
        count_boxes(path) for path in output_files
    )

    print("\n========== FINAL CANDIDATE COMPLETE ==========")
    print("Images:", len(output_files))
    print("Total boxes:", total_boxes)

    for image_id in sorted(REPLACE_IDS):
        print(
            f"{image_id}: "
            f"{count_boxes(OUTPUT_DIR / (image_id + '.txt'))} boxes"
        )

    print("Output labels:", OUTPUT_DIR)
    print("Output summary:", OUTPUT_SUMMARY)
    print("Original labels preserved: YES")
    print("Previous corrected labels preserved: YES")


if __name__ == "__main__":
    main()
