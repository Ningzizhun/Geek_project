from pathlib import Path

files = [
    Path(r"C:\Fruit Ripeness\train\labels\3_jpeg.rf.c71a2a60c3fbedd114dd5ee4364c0165.txt"),
    Path(r"C:\Fruit Ripeness\test\labels\rotated_by_15_Screen-Shot-2018-06-13-at-12-00-43-AM_png.rf.03556e25e6b89a8d10182563ad4ed11b.txt"),
]

for file in files:

    print("\n==========", file.name, "==========")

    parts = file.read_text(encoding="utf-8").split()

    class_id = int(float(parts[0]))
    coords = [float(x) for x in parts[1:]]

    print("类别ID：", class_id)
    print("坐标数量：", len(coords))

    if len(coords) < 6 or len(coords) % 2 != 0:
        print("坐标格式异常")
        continue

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

    print("转换后的检测框：")
    print(
        f"{class_id} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{width:.6f} "
        f"{height:.6f}"
    )