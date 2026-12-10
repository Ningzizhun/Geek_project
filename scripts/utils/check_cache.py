from pathlib import Path
import numpy as np

cache_path = Path(
    r"D:\Geek_Project\datasets\apple_orange_8\valid\labels.cache"
)

print("缓存文件是否存在：", cache_path.exists())

if cache_path.exists():
    cache = np.load(str(cache_path), allow_pickle=True).item()

    print("\n缓存中的统计信息：")
    print("图片数量：", cache.get("found"))
    print("缺失数量：", cache.get("missing"))
    print("损坏数量：", cache.get("corrupt"))

    print("\n缓存中的类别统计：")
    print(cache.get("results"))

    from pathlib import Path
    import numpy as np
    from collections import Counter

    cache_path = Path(
        r"D:\Geek_Project\datasets\apple_orange_8\valid\labels.cache"
    )

    cache = np.load(str(cache_path), allow_pickle=True).item()

    print("缓存中的全部字段：")
    print(cache.keys())

    labels = cache.get("labels", [])

    counts = Counter()

    for label in labels:
        classes = label["cls"].flatten()

        for class_id in classes:
            counts[int(class_id)] += 1

    names = [
        "Apple_Overripe",
        "Apple_Ripe",
        "Apple_Rotten",
        "Apple_Unripe",
        "Orange_Overripe",
        "Orange_Ripe",
        "Orange_Rotten",
        "Orange_Unripe",
    ]

    print("\nYOLO缓存中的类别数量：")

    for i, name in enumerate(names):
        print(name, counts[i])

    print("\n缓存中的目标总数：", sum(counts.values()))

    from ultralytics import YOLO


    model = YOLO(
        r"D:\Geek_Project\runs\apple_orange_yolo11n\weights\best.pt"
    )


    metrics = model.val(
        data=r"D:\Geek_Project\datasets\apple_orange_8\data.yaml",
        split="val",
        workers=0,
        device=0,
        plots=False
    )

    print("\n========== 重新验证结果 ==========")

    print("验证集总目标数：", metrics.box.nt_per_class.sum())

    print("\n各类别实际目标数：")

    for i, name in enumerate(metrics.names.values()):
        print(name, metrics.box.nt_per_class[i])

    print("\n========== 验证完成 ==========")