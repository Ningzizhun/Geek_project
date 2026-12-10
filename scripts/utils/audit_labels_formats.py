from pathlib import Path
from collections import Counter

DATASET = Path(r"C:\Fruit Ripeness")

for split in ["train", "valid", "test"]:

    label_dir = DATASET / split / "labels"

    stats = Counter()
    examples = []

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
                stats["invalid"] += 1
                continue

            if len(coords) == 4:
                stats["detect"] += 1

            elif len(coords) >= 6 and len(coords) % 2 == 0:
                stats["segment"] += 1

                if len(examples) < 5:
                    examples.append(
                        (label_file.name, line_number, class_id, len(coords))
                    )

            else:
                stats["invalid"] += 1

    print(f"\n========== {split.upper()} ==========")
    print("标准检测标注行：", stats["detect"])
    print("多边形分割标注行：", stats["segment"])
    print("异常标注行：", stats["invalid"])

    print("\n分割标注示例：")
    for example in examples:
        print(example)