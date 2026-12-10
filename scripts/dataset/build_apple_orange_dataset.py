from pathlib import Path
import shutil
import math
from collections import Counter



SOURCE_DIR = Path(r"C:\Fruit Ripeness")

OUTPUT_DIR = Path(
    r"D:\Geek_Project\datasets\apple_orange_8"
)



CLASS_MAPPING = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,

    20: 4,
    21: 5,
    22: 6,
    23: 7,
}


CLASS_NAMES = [
    "Apple_Overripe",
    "Apple_Ripe",
    "Apple_Rotten",
    "Apple_Unripe",
    "Orange_Overripe",
    "Orange_Ripe",
    "Orange_Rotten",
    "Orange_Unripe",
]


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def convert_label_line(line):

    parts = line.split()

    if not parts:
        return None

    old_id = int(float(parts[0]))

    # 非目标水果直接跳过
    if old_id not in CLASS_MAPPING:
        return None

    new_id = CLASS_MAPPING[old_id]

    coords = [float(x) for x in parts[1:]]

    if not all(math.isfinite(x) for x in coords):
        raise ValueError("发现非有限坐标")

    # 普通YOLO检测格式
    if len(coords) == 4:

        x_center, y_center, width, height = coords

    # YOLO多边形分割格式
    elif len(coords) >= 6 and len(coords) % 2 == 0:

        x_coords = coords[0::2]
        y_coords = coords[1::2]

        x_min = min(x_coords)
        x_max = max(x_coords)

        y_min = min(y_coords)
        y_max = max(y_coords)

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2

        width = x_max - x_min
        height = y_max - y_min

    else:
        raise ValueError(
            f"目标水果标签格式异常：{line}"
        )

    # 检查坐标是否合理
    if not (
        0 <= x_center <= 1
        and 0 <= y_center <= 1
        and 0 < width <= 1
        and 0 < height <= 1
    ):
        raise ValueError(
            f"检测框坐标超出范围：{line}"
        )

    return (
        f"{new_id} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{width:.6f} "
        f"{height:.6f}"
    )


# 4. 构建三个数据集
for split in ["train", "valid", "test"]:

    source_images = SOURCE_DIR / split / "images"
    source_labels = SOURCE_DIR / split / "labels"

    output_images = OUTPUT_DIR / split / "images"
    output_labels = OUTPUT_DIR / split / "labels"

    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    class_counts = Counter()

    selected_images = 0
    converted_segments = 0

    for image_path in source_images.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = source_labels / (
            image_path.stem + ".txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        new_lines = []

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            parts = line.split()

            old_id = int(float(parts[0]))

            if old_id not in CLASS_MAPPING:
                continue

            if len(parts) > 5:
                converted_segments += 1

            new_line = convert_label_line(line)

            if new_line is not None:

                new_lines.append(new_line)

                new_id = int(new_line.split()[0])

                class_counts[new_id] += 1

        if new_lines:

            shutil.copy2(
                image_path,
                output_images / image_path.name
            )

            (output_labels / label_path.name).write_text(
                "\n".join(new_lines) + "\n",
                encoding="utf-8"
            )

            selected_images += 1

    print(f"\n========== {split.upper()} ==========")

    print("筛选图片数量：", selected_images)

    print("转换的分割标注数量：", converted_segments)

    for class_id, name in enumerate(CLASS_NAMES):

        print(
            f"{name}: {class_counts[class_id]}"
        )



yaml_content = (
    f"path: {OUTPUT_DIR.as_posix()}\n"
    "train: train/images\n"
    "val: valid/images\n"
    "test: test/images\n\n"
    "names:\n"
)

for class_id, name in enumerate(CLASS_NAMES):

    yaml_content += f"  {class_id}: {name}\n"


(OUTPUT_DIR / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


print("\n数据集重新构建完成！")
print("保存位置：", OUTPUT_DIR)



from pathlib import Path
from collections import Counter

DATASET = Path(
    r"D:\Geek_Project\datasets\apple_orange_8"
)

for split in ["train", "valid", "test"]:

    image_dir = DATASET / split / "images"
    label_dir = DATASET / split / "labels"

    images = {
        p.stem for p in image_dir.iterdir()
        if p.suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        }
    }

    labels = {
        p.stem for p in label_dir.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    class_counts = Counter()
    invalid_lines = 0
    invalid_boxes = 0

    for label_file in label_dir.glob("*.txt"):

        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid_lines += 1
                continue

            if not 0 <= class_id <= 7:
                invalid_lines += 1
                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):
                invalid_boxes += 1
                continue

            class_counts[class_id] += 1

    print(f"\n========== {split.upper()} ==========")

    print("图片数量：", len(images))
    print("标签数量：", len(labels))
    print("缺少标签：", len(missing_labels))
    print("缺少图片：", len(missing_images))
    print("异常标签行：", invalid_lines)
    print("异常检测框：", invalid_boxes)

    print("类别统计：")

    for class_id in range(8):
        print(
            f"类别 {class_id}: {class_counts[class_id]}"
        )