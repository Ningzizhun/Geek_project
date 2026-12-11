
from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import cv2
import numpy as np

ROOT = Path(
    r"D:\Geek_Project\datasets\real_fruit_photos\raw"
)

REPORT_DIR = Path(
    r"D:\Geek_Project\datasets\real_fruit_photos\reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = REPORT_DIR / "real_photo_manifest.csv"

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# 1. 按文件内容归并重复图片
groups = defaultdict(list)

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    if path.suffix.lower() not in EXTENSIONS:
        continue

    digest = hashlib.md5(path.read_bytes()).hexdigest()

    groups[digest].append(path)

# 2. 建立清单
rows = []

for index, (digest, paths) in enumerate(
    groups.items(), start=1
):
    folders = sorted({
        path.parent.name.lower()
        for path in paths
    })

    # 根据原始目录生成初步类别建议
    has_apple = "apple" in folders
    has_orange = "orange" in folders
    has_unclassified = "unclassified" in folders

    if has_apple and has_orange:
        candidate = "Apple+Orange"
    elif has_apple:
        candidate = "Apple"
    elif has_orange:
        candidate = "Orange"
    else:
        candidate = "Unknown"

    # 多目录来源、未分类图片都需要重点复核
    if (
        has_unclassified
        or (has_apple and has_orange)
        or candidate == "Unknown"
    ):
        review = "YES"
    else:
        review = "YES"

    # 使用第一份文件读取图像尺寸
    representative = paths[0]

    data = np.fromfile(
        str(representative),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:
        width = 0
        height = 0
        image_status = "READ_ERROR"
    else:
        height, width = image.shape[:2]
        image_status = "OK"

    rows.append({
        "image_id": f"RF{index:04d}",
        "filename": representative.name,
        "md5": digest,
        "width": width,
        "height": height,
        "candidate_class": candidate,
        "source_folders": ";".join(folders),
        "source_file_count": len(paths),
        "review_required": review,
        "annotation_status": "NOT_STARTED",
        "image_status": image_status,
        "representative_path": str(representative),
        "all_source_paths": " | ".join(
            str(path) for path in paths
        )
    })

# 3. 写入CSV
fieldnames = list(rows[0].keys()) if rows else []

with OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)

# 4. 输出统计
print("========== PHOTO MANIFEST ==========")
print("Unique images:", len(rows))
print("Image read errors:", sum(
    row["image_status"] != "OK"
    for row in rows
))

print("\nCandidate class statistics:")

for candidate in sorted({
    row["candidate_class"] for row in rows
}):
    count = sum(
        row["candidate_class"] == candidate
        for row in rows
    )
    print(f"{candidate}: {count}")

print("\nCross-folder duplicate images:", sum(
    row["source_file_count"] > 1
    for row in rows
))

print("\nCSV saved to:")
print(OUTPUT)
