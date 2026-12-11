from pathlib import Path
from collections import Counter
import cv2
import json
import textwrap
import numpy as np
from ultralytics import YOLO

from fruit_tracking import parse_result, MODEL_PATH, TRACKER_CONFIG

ROOT = Path(r"D:\Geek_Project")
WORK = ROOT / "deployment" / "demo" / "four_class_tracking"

SOURCE = WORK / "four_class_input.mp4"
OUTPUT = WORK / "fruit_detection_tracking_demo.mp4"
JSONL = WORK / "fruit_detection_tracking_demo.jsonl"
SUMMARY = WORK / "fruit_detection_tracking_summary.json"

TARGET_IDS = [1, 3, 5, 7]
TARGET_NAMES = {
    "Apple_Ripe",
    "Apple_Unripe",
    "Orange_Ripe",
    "Orange_Unripe",
}

# 16:9 final video: 1600 x 900
VIDEO_W = 1600
VIDEO_H = 900
PANEL_W = 800
PANEL_H = 450
JSON_H = 450

CONF = 0.25
IOU = 0.45
IMGSZ = 320
DEVICE = 0


def header(panel, title):
    cv2.rectangle(panel, (0, 0), (PANEL_W, 38), (32, 32, 32), -1)
    cv2.putText(
        panel, title, (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.68,
        (235, 235, 235), 1, cv2.LINE_AA
    )


def draw_detections(frame, result, tracking=False):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return frame

    xyxy = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()

    if boxes.id is not None:
        ids = boxes.id.cpu().numpy().astype(int)
    else:
        ids = [None] * len(xyxy)

    for box, cid, conf, track_id in zip(xyxy, classes, confs, ids):
        name = result.names.get(int(cid), str(cid))
        if name not in TARGET_NAMES:
            continue

        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(
            frame, (x1, y1), (x2, y2),
            (60, 220, 60), 2
        )

        if tracking and track_id is not None:
            label = f"{name} ID:{track_id} {conf:.2f}"
        else:
            label = f"{name} {conf:.2f}"

        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
        )

        top = max(0, y1 - th - 9)
        cv2.rectangle(
            frame, (x1, top),
            (x1 + tw + 8, top + th + 8),
            (60, 220, 60), -1
        )
        cv2.putText(
            frame, label, (x1 + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            (10, 10, 10), 1, cv2.LINE_AA
        )

    return frame


def make_json_panel(frame_index, records, total_detections):
    panel = np.zeros((JSON_H, VIDEO_W, 3), dtype=np.uint8)

    cv2.rectangle(panel, (0, 0), (VIDEO_W, 38), (32, 32, 32), -1)
    cv2.putText(
        panel, "OUTPUT / REAL-TIME JSON RECORDS",
        (16, 26), cv2.FONT_HERSHEY_SIMPLEX,
        0.68, (235, 235, 235), 1, cv2.LINE_AA
    )

    cv2.putText(
        panel,
        f"Frame: {frame_index}    Current frame records: {len(records)}"
        f"    Cumulative detections: {total_detections}",
        (16, 65), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (190, 190, 190), 1, cv2.LINE_AA
    )

    y = 96

    if not records:
        cv2.putText(
            panel, "[]", (18, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (180, 210, 180), 1, cv2.LINE_AA
        )
        return panel

    for record in records:
        line = json.dumps(
            record, ensure_ascii=False,
            separators=(",", ":"), default=str
        )

        wrapped = textwrap.wrap(
            line, width=205,
            break_long_words=True,
            break_on_hyphens=False
        )

        for part in wrapped:
            if y > JSON_H - 14:
                return panel

            cv2.putText(
                panel, part, (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (170, 220, 170), 1, cv2.LINE_AA
            )
            y += 19

        y += 3

    return panel


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    print("Model:", MODEL_PATH)
    print("Input:", SOURCE)

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(SOURCE))
    if not cap.isOpened():
        raise RuntimeError("Cannot open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0:
        fps = 20.0

    writer = cv2.VideoWriter(
        str(OUTPUT),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (VIDEO_W, VIDEO_H)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot create output MP4")

    frame_total = 0
    detection_total = 0
    class_counts = Counter()
    unique_tracks = set()

    print("Expected frames:", expected_frames)
    print("Starting YOLO + ByteTrack...")
    print("Only the four requested classes will be processed.")

    try:
        with open(JSONL, "w", encoding="utf-8") as jf:
            results = model.track(
                source=str(SOURCE),
                stream=True,
                persist=True,
                tracker=TRACKER_CONFIG,
                conf=CONF,
                iou=IOU,
                imgsz=IMGSZ,
                device=DEVICE,
                classes=TARGET_IDS,
                verbose=False
            )

            for frame_index, result in enumerate(results):
                original = result.orig_img.copy()

                detection = draw_detections(
                    original.copy(), result, tracking=False
                )
                tracking = draw_detections(
                    original.copy(), result, tracking=True
                )

                records = [
                    r for r in parse_result(result, frame_index)
                    if r.get("class_name") in TARGET_NAMES
                ]

                for record in records:
                    jf.write(
                        json.dumps(
                            record, ensure_ascii=False, default=str
                        ) + "\n"
                    )

                    detection_total += 1
                    class_counts[record.get("class_name", "Unknown")] += 1

                    tid = record.get("track_id")
                    if tid is not None:
                        unique_tracks.add(str(tid))

                jf.flush()

                detection = cv2.resize(
                    detection, (PANEL_W, PANEL_H)
                )
                tracking = cv2.resize(
                    tracking, (PANEL_W, PANEL_H)
                )

                header(detection, "1 - OBJECT DETECTION")
                header(tracking, "2 - OBJECT TRACKING")

                json_panel = make_json_panel(
                    frame_index, records, detection_total
                )

                # Two moving video views above, live JSON below.
                top = cv2.hconcat([detection, tracking])
                combined = cv2.vconcat([top, json_panel])

                writer.write(combined)
                frame_total += 1

                if frame_total % 100 == 0:
                    print(
                        f"Processed {frame_total}/{expected_frames} "
                        f"| detections={detection_total} "
                        f"| tracks={len(unique_tracks)}"
                    )

    finally:
        writer.release()

    summary = {
        "input_video": str(SOURCE),
        "output_video": str(OUTPUT),
        "jsonl": str(JSONL),
        "processed_frames": frame_total,
        "expected_frames": expected_frames,
        "fps": fps,
        "resolution": f"{VIDEO_W}x{VIDEO_H}",
        "total_detections": detection_total,
        "unique_track_ids": len(unique_tracks),
        "class_detection_counts": dict(class_counts),
        "model": str(MODEL_PATH),
        "tracker": str(TRACKER_CONFIG),
        "confidence": CONF,
        "iou": IOU,
        "imgsz": IMGSZ,
    }

    with open(SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== VIDEO COMPLETE ==========")
    print("Frames:", frame_total)
    print("Detections:", detection_total)
    print("Unique track IDs:", len(unique_tracks))
    print("Class counts:", dict(class_counts))
    print("Video:", OUTPUT)
    print("JSONL:", JSONL)
    print("Summary:", SUMMARY)


if __name__ == "__main__":
    main()
