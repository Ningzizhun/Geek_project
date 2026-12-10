
from pathlib import Path
import shutil
from collections import Counter


SOURCE_DIR = Path(r"C:\Fruit Ripeness")


OUTPUT_DIR = Path(r"D:\Geek_project\datasets\fruit_ripeness_24")


CLASS_MAP = {
    **{i: i for i in range(16)},
    20: 16,
    21: 17,
    22: 18,
    23: 19,
    28: 20,
    29: 21,
    30: 22,
    31: 23,
}

# 4. 新数据集的24个类别名称
CLASS_NAMES = [
    "Apple Overripe", "Apple Ripe", "Apple Rotten", "Apple Unripe",
    "Banana Overripe", "Banana Ripe", "Banana Rotten", "Banana Unripe",
    "Grape Overripe", "Grape Ripe", "Grape Rotten", "Grape Unripe",
    "Mango Overripe", "Mango Ripe", "Mango Rotten", "Mango Unripe",
    "Orange Overripe", "Orange Ripe", "Orange Rotten", "Orange Unripe",
    "Pear Overripe", "Pear Ripe", "Pear Rotten", "Pear Unripe",
]


def process_split(split):
    """处理一个数据集划分：train、valid 或 test"""

    image_dir = SOURCE_DIR / split / "images"
    label_dir = SOURCE_DIR / split / "labels"

    output_image_dir = OUTPUT_DIR / split / "images"
    output_label_dir = OUTPUT_DIR / split / "labels"

    output_image_dir.mkdir(parents=True)
    output_label_dir.mkdir(parents=True)

    image_files = {
        p.stem: p for p in image_dir.iterdir()
        if p.is_file()
    }

    class_counter = Counter()
    kept_images = 0
    skipped_labels = 0

    for label_file in label_dir.glob("*.txt"):

        image_file = image_files.get(label_file.stem)

        if image_file is None:
            print(f"找不到对应图片：{label_file.name}")
            continue

        new_lines = []

        with label_file.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"标签格式异常：{label_file}，内容：{line}"
                    )

                old_class = int(parts[0])

                if old_class not in CLASS_MAP:
                    continue

                new_class = CLASS_MAP[old_class]
                new_line = " ".join(
                    [str(new_class)] + parts[1:]
                )

                new_lines.append(new_line)
                class_counter[new_class] += 1


        if new_lines:
            shutil.copy2(image_file, output_image_dir / image_file.name)

            new_label_file = output_label_dir / label_file.name
            new_label_file.write_text(
                "\n".join(new_lines) + "\n",
                encoding="utf-8"
            )

            kept_images += 1
        else:
            skipped_labels += 1

    print(f"\n{split} 处理完成")
    print(f"保留图片：{kept_images}")
    print(f"跳过图片：{skipped_labels}")
    print(f"保留目标框：{sum(class_counter.values())}")

    return class_counter


def main():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(f"找不到原始数据集：{SOURCE_DIR}")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"输出目录已经存在：{OUTPUT_DIR}\n"
            "请先检查旧结果，不要直接覆盖。"
        )

    for split in ["train", "valid", "test"]:
        if not (SOURCE_DIR / split / "images").exists():
            raise FileNotFoundError(f"缺少图片目录：{split}/images")
        if not (SOURCE_DIR / split / "labels").exists():
            raise FileNotFoundError(f"缺少标签目录：{split}/labels")

    OUTPUT_DIR.mkdir(parents=True)

    total_counter = Counter()

    for split in ["train", "valid", "test"]:
        result = process_split(split)
        total_counter.update(result)

    # 生成新的 data.yaml
    yaml_content = [
        f"path: {OUTPUT_DIR.as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "nc: 24",
        "names:"
    ]

    for index, name in enumerate(CLASS_NAMES):
        yaml_content.append(f'  {index}: "{name}"')

    (OUTPUT_DIR / "data.yaml").write_text(
        "\n".join(yaml_content) + "\n",
        encoding="utf-8"
    )

    print("\n========== 全部处理完成 ==========")
    print(f"新数据集位置：{OUTPUT_DIR}")
    print(f"保留目标框总数：{sum(total_counter.values())}")

    print("\n各类别目标框数量：")
    for index, name in enumerate(CLASS_NAMES):
        print(f"{index:2d} {name}: {total_counter[index]}")


if __name__ == "__main__":
    main()
