
from pathlib import Path
import csv
from collections import Counter

ROOT = Path(r"D:\Geek_Project")

DATA_ROOT = ROOT / "datasets" / "real_fruit_photos"

BASE = DATA_ROOT / "candidate_yolo_dataset_v2_262"

SOURCES = {
    "initial_320": (
        BASE / "labels" / "train",
        BASE / "candidate_summary.csv",
    ),
    "retry_640": (
        DATA_ROOT / "reports"
        / "zero_detection_retry_v2_262_640_conf005"
        / "labels",
        DATA_ROOT / "reports"
        / "zero_detection_retry_v2_262_640_conf005"
        / "retry_summary.csv",
    ),
    "retry_960": (
        DATA_ROOT / "reports"
        / "remaining_miss_retry_v2_262_960_conf001"
        / "labels",
        DATA_ROOT / "reports"
        / "remaining_miss_retry_v2_262_960_conf001"
        / "retry_summary.csv",
    ),
}

OUTPUT = (
    DATA_ROOT / "reports"
    / "candidate_label_quality_v2_262"
)

IOU_DUPLICATE = 0.80
IOU_MATCH = 0.50

CLASS_NAMES = {
    0: "Apple",
    1: "Orange",
}


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_labels(path):
    detections = []

    if not path.is_file():
        return detections

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 5:
                print(
                    f"WARNING: Invalid label line: "
                    f"{path}, line {line_number}"
                )
                continue

            try:
                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
            except ValueError:
                continue

            if class_id not in CLASS_NAMES:
                continue

            if (
                not all(0 <= v <= 1 for v in (cx, cy, w, h))
                or w <= 0
                or h <= 0
            ):
                print(
                    f"WARNING: Invalid coordinates: "
                    f"{path}, line {line_number}"
                )
                continue

            detections.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
            })

    return detections


def box_iou(a, b):
    ax1 = a["cx"] - a["w"] / 2
    ay1 = a["cy"] - a["h"] / 2
    ax2 = a["cx"] + a["w"] / 2
    ay2 = a["cy"] + a["h"] / 2

    bx1 = b["cx"] - b["w"] / 2
    by1 = b["cy"] - b["h"] / 2
    bx2 = b["cx"] + b["w"] / 2
    by2 = b["cy"] + b["h"] / 2

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    intersection = iw * ih

    area_a = a["w"] * a["h"]
    area_b = b["w"] * b["h"]

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def find_internal_duplicates(detections):
    pairs = []

    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            a = detections[i]
            b = detections[j]

            if a["class_id"] != b["class_id"]:
                continue

            iou = box_iou(a, b)

            if iou >= IOU_DUPLICATE:
                pairs.append((i, j, iou))

    return pairs


def compare_sources(source_a, source_b):
    same_class_matches = []
    class_conflicts = []

    for i, a in enumerate(source_a):
        for j, b in enumerate(source_b):
            iou = box_iou(a, b)

            if iou < IOU_MATCH:
                continue

            if a["class_id"] == b["class_id"]:
                same_class_matches.append((i, j, iou))
            else:
                class_conflicts.append((i, j, iou))

    return same_class_matches, class_conflicts


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("========== INPUT CHECK ==========")

    for source_name, (label_dir, summary_path) in SOURCES.items():
        if not label_dir.is_dir():
            raise FileNotFoundError(label_dir)

        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)

        print(source_name, "PASS")

    initial_records = read_csv(SOURCES["initial_320"][1])

    if not initial_records:
        raise RuntimeError("Initial candidate summary is empty")

    image_ids = sorted({
        row["image_id"] for row in initial_records
    })

    if len(image_ids) != 262:
        print(
            "WARNING: Expected 262 images, got:",
            len(image_ids)
        )

    source_summaries = {}

    for source_name, (_, summary_path) in SOURCES.items():
        source_summaries[source_name] = {
            row["image_id"]: row
            for row in read_csv(summary_path)
        }

    image_rows = []
    box_rows = []

    total_counts = Counter()
    risk_counts = Counter()

    print("\n========== ANALYSIS ==========")

    for image_id in image_ids:
        all_detections = {}

        for source_name, (label_dir, _) in SOURCES.items():
            label_path = label_dir / f"{image_id}.txt"
            all_detections[source_name] = read_labels(label_path)

        counts = {
            name: len(items)
            for name, items in all_detections.items()
        }

        for name, count in counts.items():
            total_counts[name] += count

        risks = []

        if not any(counts.values()):
            risks.append("NO_DETECTION")

        nonzero_sources = sum(
            count > 0 for count in counts.values()
        )

        if nonzero_sources == 1 and any(counts.values()):
            risks.append("SINGLE_SOURCE_ONLY")

        internal_duplicate_count = 0

        for source_name, detections in all_detections.items():
            duplicates = find_internal_duplicates(detections)

            internal_duplicate_count += len(duplicates)

            for i, j, iou in duplicates:
                box_rows.append({
                    "image_id": image_id,
                    "source": source_name,
                    "issue": "INTERNAL_DUPLICATE",
                    "box_a": i,
                    "box_b": j,
                    "iou": round(iou, 4),
                    "class_a": detections[i]["class_name"],
                    "class_b": detections[j]["class_name"],
                })

        if internal_duplicate_count:
            risks.append("INTERNAL_DUPLICATE")

        cross_conflicts = 0
        cross_matches = 0

        source_names = list(SOURCES.keys())

        for i in range(len(source_names)):
            for j in range(i + 1, len(source_names)):
                name_a = source_names[i]
                name_b = source_names[j]

                matches, conflicts = compare_sources(
                    all_detections[name_a],
                    all_detections[name_b],
                )

                cross_matches += len(matches)
                cross_conflicts += len(conflicts)

                for box_a, box_b, iou in conflicts:
                    det_a = all_detections[name_a][box_a]
                    det_b = all_detections[name_b][box_b]

                    box_rows.append({
                        "image_id": image_id,
                        "source": f"{name_a} vs {name_b}",
                        "issue": "CROSS_SOURCE_CLASS_CONFLICT",
                        "box_a": box_a,
                        "box_b": box_b,
                        "iou": round(iou, 4),
                        "class_a": det_a["class_name"],
                        "class_b": det_b["class_name"],
                    })

        if cross_conflicts:
            risks.append("CROSS_SOURCE_CLASS_CONFLICT")

        if cross_matches:
            risks.append("CROSS_SOURCE_MATCH")

        if (
            counts["initial_320"] == 0
            and (
                counts["retry_640"] > 0
                or counts["retry_960"] > 0
            )
        ):
            risks.append("RETRY_ONLY_DETECTION")

        if (
            counts["retry_640"] > 0
            and counts["retry_960"] > 0
        ):
            risks.append("MULTI_RETRY_DETECTION")

        for risk in risks:
            risk_counts[risk] += 1

        image_rows.append({
            "image_id": image_id,
            "initial_320": counts["initial_320"],
            "retry_640": counts["retry_640"],
            "retry_960": counts["retry_960"],
            "total_boxes": sum(counts.values()),
            "internal_duplicate_pairs": internal_duplicate_count,
            "cross_source_matches": cross_matches,
            "cross_source_class_conflicts": cross_conflicts,
            "risk_flags": "|".join(risks) if risks else "NO_RULE_TRIGGERED",
        })

    image_report = OUTPUT / "image_quality_summary.csv"
    box_report = OUTPUT / "box_conflict_details.csv"
    stats_report = OUTPUT / "quality_statistics.txt"

    with image_report.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = list(image_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(image_rows)

    with box_report.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = [
            "image_id",
            "source",
            "issue",
            "box_a",
            "box_b",
            "iou",
            "class_a",
            "class_b",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(box_rows)

    with stats_report.open(
        "w", encoding="utf-8"
    ) as f:
        f.write("CANDIDATE LABEL QUALITY ANALYSIS\n")
        f.write("=" * 45 + "\n\n")

        f.write(f"Images analyzed: {len(image_ids)}\n\n")

        f.write("Detection counts by source:\n")
        for name, count in total_counts.items():
            f.write(f"{name}: {count}\n")

        f.write("\nRisk image counts:\n")
        for name, count in risk_counts.items():
            f.write(f"{name}: {count}\n")

        f.write("\n")
        f.write(f"Box issue records: {len(box_rows)}\n")

        f.write("\nImportant limitations:\n")
        f.write(
            "- This analysis compares box geometry and class IDs only.\n"
        )
        f.write(
            "- YOLO label files do not contain confidence scores.\n"
        )
        f.write(
            "- Matching boxes do not prove that the fruit is correctly classified.\n"
        )
        f.write(
            "- This program cannot reliably identify pears or other non-target fruits.\n"
        )
        f.write(
            "- This program cannot determine whether all real fruits were detected.\n"
        )
        f.write(
            "- No original labels or images were modified.\n"
        )

    print("\n========== COMPLETE ==========")
    print("Images analyzed:", len(image_ids))

    print("\nDetection counts:")
    for name, count in total_counts.items():
        print(f"{name}: {count}")

    print("\nRisk image counts:")
    for name, count in risk_counts.items():
        print(f"{name}: {count}")

    print("\nBox issue records:", len(box_rows))
    print("Image report:", image_report)
    print("Box report:", box_report)
    print("Statistics:", stats_report)

    print("\nOriginal labels were not modified.")


if __name__ == "__main__":
    main()
