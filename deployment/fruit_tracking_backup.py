
from pathlib import Path
import argparse
import json

from ultralytics import YOLO

from fruit_output_mapper import map_detection, CLASS_MAPPING
from fruit_task_manager import FruitTaskManager


# ==============================
# 1. 项目路径
# ==============================

BASE_DIR = Path(__file__).parent

MODEL_PATH = (
    BASE_DIR.parent
    / "runs"
    / "apple_orange_yolo11n_clean_v2"
    / "weights"
    / "best.pt"
)

TRACKER_CONFIG = "bytetrack.yaml"

OUTPUT_DIR = BASE_DIR / "test_results" / "tracking"


# ==============================
# 2. 输入源处理
# ==============================

def parse_source(source):

    if source.isdigit():
        return int(source)

    path = Path(source)

    if not path.exists():
        raise FileNotFoundError(
            f"视频文件不存在：{path}"
        )

    return str(path)


# ==============================
# 3. 单帧结果解析
# ==============================

def parse_result(result, frame_index):

    records = []

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return records

    xyxy_list = boxes.xyxy.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()

    if boxes.id is not None:
        track_ids = boxes.id.int().cpu().tolist()
    else:
        track_ids = [None] * len(boxes)

    for xyxy, class_id, confidence, track_id in zip(
        xyxy_list,
        cls_list,
        conf_list,
        track_ids
    ):

        class_id = int(class_id)

        mapping = map_detection(class_id)

        record = {
            "frame_index": frame_index,
            "track_id": track_id,
            "class_id": class_id,
            "class_name": CLASS_MAPPING.get(
                class_id, {}
            ).get("name", "UNKNOWN"),
            "confidence": round(float(confidence), 4),
            "bbox_xyxy": [
                round(float(value), 2)
                for value in xyxy
            ],

            "DATA[3]": mapping["DATA[3]"],
            "DATA[4]": mapping["DATA[4]"],
            "DATA[5]": mapping["DATA[5]"],

            "expected_outlet": mapping["expected_outlet"],
            "mapping_status": mapping["status"],

            "task_eligible": (
                track_id is not None
                and mapping["DATA[5]"] == 3
                and mapping["expected_outlet"] in (1, 2, 3)
            )
        }

        records.append(record)

    return records


# ==============================
# 4. 连续视频跟踪与任务管理
# ==============================

def run_tracking(source, show=False):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型文件不存在：{MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tracking_file = OUTPUT_DIR / "tracking_results.jsonl"

    task_file = OUTPUT_DIR / "sorting_tasks.json"

    model = YOLO(str(MODEL_PATH))

    # 每次运行建立独立任务管理器
    manager = FruitTaskManager()

    frame_index = 0
    total_detections = 0
    total_tracked = 0

    task_created = 0
    task_duplicate = 0
    task_invalid = 0

    print("========== TRACKING START ==========")
    print("Model:", MODEL_PATH)
    print("Source:", source)
    print("Tracker:", TRACKER_CONFIG)

    try:

        with open(
            tracking_file,
            "w",
            encoding="utf-8"
        ) as f:

            results = model.track(
                source=source,
                stream=True,
                persist=True,
                tracker=TRACKER_CONFIG,
                conf=0.25,
                iou=0.45,
                imgsz=320,
                device=0,
                verbose=False
            )

            for result in results:

                frame_index += 1

                records = parse_result(
                    result,
                    frame_index
                )

                total_detections += len(records)

                for record in records:

                    if record["track_id"] is not None:
                        total_tracked += 1

                    # 将当前水果记录提交给任务管理器
                    task_status = manager.submit_detection(
                        record
                    )

                    record["task_status"] = task_status

                    if task_status == "CREATED":
                        task_created += 1

                    elif task_status == "DUPLICATE":
                        task_duplicate += 1

                    else:
                        task_invalid += 1

                    f.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    print(
                        f"Frame={frame_index} "
                        f"ID={record['track_id']} "
                        f"Class={record['class_name']} "
                        f"Outlet={record['expected_outlet']} "
                        f"Task={task_status}"
                    )

                if show:
                    import cv2

                    frame = result.plot()

                    cv2.imshow(
                        "Fruit Tracking",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:

        if show:
            import cv2
            cv2.destroyAllWindows()

    # 导出所有任务
    manager.export_json(task_file)

    print("\n========== TRACKING SUMMARY ==========")
    print("Frames:", frame_index)
    print("Detections:", total_detections)
    print("Tracked detections:", total_tracked)

    print("\n========== TASK SUMMARY ==========")
    print("Created:", task_created)
    print("Duplicate:", task_duplicate)
    print("Invalid:", task_invalid)
    print("Pending:", len(manager.get_queue_snapshot()))

    print("\nTracking records:", tracking_file)
    print("Sorting tasks:", task_file)

    print("\nTRACKING FINISHED")


# ==============================
# 5. 程序入口
# ==============================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Fruit YOLO + ByteTrack + FIFO Task Manager"
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="视频文件路径或摄像头编号，例如 0"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="显示实时跟踪画面"
    )

    args = parser.parse_args()

    source = parse_source(args.source)

    run_tracking(
        source=source,
        show=args.show
    )


