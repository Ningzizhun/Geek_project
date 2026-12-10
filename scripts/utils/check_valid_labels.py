from pathlib import Path
from collections import Counter

from pathlib import Path
from collections import Counter

label_dir = Path(
    r"D:\Geek_Project\datasets\apple_orange_8\valid\labels"
)

counts = Counter()

for file in label_dir.glob("*.txt"):
    for line in file.read_text(encoding="utf-8").splitlines():
        parts = line.split()

        if len(parts) == 5:
            counts[int(parts[0])] += 1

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

print("验证集实际标签数量：")

for i, name in enumerate(names):
    print(name, counts[i])

print("总目标数：", sum(counts.values()))

