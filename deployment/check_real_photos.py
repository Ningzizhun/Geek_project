from pathlib import Path
from collections import Counter
import cv2
import numpy as np

root = Path(r"D:\Geek_Project\datasets\real_fruit_photos\raw")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total = 0

for folder in ["apple", "orange", "unclassified"]:
    directory = root / folder
    sizes = Counter()
    bad = []

    for path in directory.iterdir():
        if path.suffix.lower() not in extensions:
            continue

        total += 1

        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)

            if img is None:
                bad.append(path.name)
            else:
                h, w = img.shape[:2]
                sizes[f"{w}x{h}"] += 1

        except Exception as e:
            bad.append(f"{path.name} | {e}")

    print(f"\n========== {folder.upper()} ==========")
    print("Readable images:", sum(sizes.values()))
    print("Unreadable images:", len(bad))
    print("Resolution distribution:")

    for size, count in sizes.most_common():
        print(f"{size}: {count}")

    if bad:
        print("Unreadable files:")
        for name in bad:
            print(name)

print("\n========== TOTAL ==========")
print("Total image files:", total)