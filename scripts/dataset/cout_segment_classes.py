from pathlib import Path
from collections import Counter

DATASET = Path(r"C:\Fruit Ripeness")

for split in ["train", "valid", "test"]:

    label_dir = DATASET / split / "labels"

    segment_counts = Counter()
    target_files = []

    for label_file in label_dir.glob("*.txt"):

        for line_number, line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(),
            start=1
        ):

            parts = line.split()

            if not parts:
                continue

            try:
                class_id = int(float(parts[0]))
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                continue

            # 只统计多边形分割标注
            if len(coords) >= 6 and len(coords) % 2 == 0:

                segment_counts[class_id] += 1

                # 只记录苹果和橙子的分割标注
                if class_id in {0, 1, 2, 3, 20, 21, 22, 23}:
                    target_files.append(
                        (label_file.name, line_number, class_id)
                    )

    print(f"\n========== {split.upper()} ==========")

    print("分割标注类别统计：")
    for class_id, count in sorted(segment_counts.items()):
        print(f"类别 {class_id}: {count} 条")

    print("\n苹果和橙子的分割标注：")
    for item in target_files:
        print(item)

    print("目标水果分割标注总数：", len(target_files))