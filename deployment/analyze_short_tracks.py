
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

jsonl_path = Path(
    r"D:\Geek_Project\deployment\test_results\tracking\tracking_results.jsonl"
)

tracks = defaultdict(list)

with jsonl_path.open("r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        track_id = record.get("track_id")

        if track_id is not None:
            tracks[str(track_id)].append(record)

print("=" * 90)
print("全部轨迹统计报告")
print("=" * 90)

summary = []

for track_id, records in tracks.items():
    records.sort(key=lambda x: x["frame_index"])

    widths = []
    heights = []
    confidences = []
    centers_x = []
    centers_y = []

    for record in records:
        x1, y1, x2, y2 = record["bbox_xyxy"]

        widths.append(x2 - x1)
        heights.append(y2 - y1)
        confidences.append(record["confidence"])

        centers_x.append((x1 + x2) / 2)
        centers_y.append((y1 + y2) / 2)

    item = {
        "track_id": track_id,
        "count": len(records),
        "first_frame": records[0]["frame_index"],
        "last_frame": records[-1]["frame_index"],
        "duration": (
            records[-1]["frame_index"]
            - records[0]["frame_index"] + 1
        ),
        "avg_conf": mean(confidences),
        "min_conf": min(confidences),
        "avg_width": mean(widths),
        "avg_height": mean(heights),
        "min_x": min(centers_x),
        "max_x": max(centers_x),
        "min_y": min(centers_y),
        "max_y": max(centers_y),
    }

    summary.append(item)

summary.sort(key=lambda x: x["first_frame"])

print(
    f"{'ID':<6}"
    f"{'次数':<7}"
    f"{'帧范围':<15}"
    f"{'平均置信度':<12}"
    f"{'平均宽':<10}"
    f"{'平均高':<10}"
    f"{'X范围':<22}"
)

for x in summary:
    print(
        f"{x['track_id']:<6}"
        f"{x['count']:<7}"
        f"{str(x['first_frame']) + '-' + str(x['last_frame']):<15}"
        f"{x['avg_conf']:<12.3f}"
        f"{x['avg_width']:<10.1f}"
        f"{x['avg_height']:<10.1f}"
        f"{str(round(x['min_x'], 1)) + '-' + str(round(x['max_x'], 1)):<22}"
    )

print("\n轨迹总数:", len(summary))
print("检测记录总数:", sum(x["count"] for x in summary))

report_path = jsonl_path.parent / "track_statistics.json"

with report_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n详细报告已保存:", report_path)


