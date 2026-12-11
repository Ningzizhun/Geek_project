
from pathlib import Path
import argparse
import json

import cv2
from ultralytics import YOLO

from fruit_output_mapper import map_detection, CLASS_MAPPING
from fruit_task_manager import FruitTaskManager


# ==============================
# 1. 项目路径与参数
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

VIDEO_OUTPUT = OUTPUT_DIR / "tracking_visualized.mp4"

# 每个Track ID至少累计检测20次，才允许创建FIFO任务
MIN_TRACK_CONFIRMATIONS = 20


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

    # 加载YOLO模型
    model = YOLO(str(MODEL_PATH))

    # 每次运行建立独立任务管理器
    manager = FruitTaskManager()

    # 每个Track ID独立累计检测次数
    track_detection_counts = {}

    # ==============================
    # 读取视频帧率
    # ==============================

    cap = cv2.VideoCapture(source)

    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if fps <= 0:
        fps = 20.0

    # 视频写入器，第一帧时初始化
    video_writer = None

    # ==============================
    # 统计变量
    # ==============================

    frame_index = 0

    total_detections = 0

    total_tracked = 0

    task_created = 0

    task_duplicate = 0

    task_invalid = 0

    task_pending_confirmation = 0

    print("========== TRACKING START ==========")

    print("Model:", MODEL_PATH)

    print("Source:", source)

    print("Tracker:", TRACKER_CONFIG)

    print("Minimum confirmations:", MIN_TRACK_CONFIRMATIONS)

    print("Video output:", VIDEO_OUTPUT)

    try:

        with open(
            tracking_file,
            "w",
            encoding="utf-8"
        ) as f:

            # YOLO + ByteTrack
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

            # ==============================
            # 逐帧处理
            # ==============================

            for result in results:

                frame_index += 1

                # 生成带检测框、类别、置信度和Track ID的画面
                annotated_frame = result.plot()

                # ==============================
                # 初始化视频写入器
                # ==============================

                if video_writer is None:

                    height, width = annotated_frame.shape[:2]

                    video_writer = cv2.VideoWriter(
                        str(VIDEO_OUTPUT),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height)
                    )

                    if not video_writer.isOpened():
                        raise RuntimeError(
                            "视频写入器初始化失败"
                        )

                # 保存当前帧
                video_writer.write(annotated_frame)

                # ==============================
                # 解析检测结果
                # ==============================

                records = parse_result(
                    result,
                    frame_index
                )

                total_detections += len(records)

                # ==============================
                # 轨迹确认与FIFO任务提交
                # ==============================

                for record in records:

                    track_id = record["track_id"]

                    if track_id is not None:
                        total_tracked += 1

                        # 累计当前Track ID的检测次数
                        track_detection_counts[track_id] = (
                            track_detection_counts.get(track_id, 0) + 1
                        )

                        confirmation_count = (
                            track_detection_counts[track_id]
                        )

                    else:
                        confirmation_count = 0

                    record["track_detection_count"] = confirmation_count

                    # ==============================
                    # 判断轨迹是否达到确认门槛
                    # ==============================

                    if track_id is None:

                        task_status = "INVALID"

                    elif confirmation_count < MIN_TRACK_CONFIRMATIONS:

                        # 尚未达到20次，不创建FIFO任务
                        task_status = "PENDING_CONFIRMATION"

                        task_pending_confirmation += 1

                    else:

                        # 达到20次后，交给原任务管理器
                        task_status = manager.submit_detection(record)

                    record["task_status"] = task_status

                    # ==============================
                    # 任务统计
                    # ==============================

                    if task_status == "CREATED":

                        task_created += 1

                    elif task_status == "DUPLICATE":

                        task_duplicate += 1

                    elif task_status == "PENDING_CONFIRMATION":

                        pass

                    else:

                        task_invalid += 1

                    # ==============================
                    # 写入逐帧检测记录
                    # ==============================

                    f.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    print(
                        f"Frame={frame_index} "
                        f"ID={track_id} "
                        f"Class={record['class_name']} "
                        f"Count={confirmation_count} "
                        f"Outlet={record['expected_outlet']} "
                        f"Task={task_status}"
                    )

                # ==============================
                # 实时画面显示
                # ==============================

                if show:

                    cv2.imshow(
                        "Fruit Tracking",
                        annotated_frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:

        # 释放视频写入器
        if video_writer is not None:
            video_writer.release()

        # 关闭显示窗口
        if show:
            cv2.destroyAllWindows()

    # ==============================
    # 5. 导出任务
    # ==============================

    manager.export_json(task_file)

    print("\n========== TRACKING SUMMARY ==========")

    print("Frames:", frame_index)

    print("Detections:", total_detections)

    print("Tracked detections:", total_tracked)

    print("\n========== TASK SUMMARY ==========")

    print("Created:", task_created)

    print("Duplicate:", task_duplicate)

    print("Invalid:", task_invalid)

    print("Waiting for confirmation:", task_pending_confirmation)

    print("FIFO queue pending:", len(manager.get_queue_snapshot()))

    print("\nTracking records:", tracking_file)

    print("Sorting tasks:", task_file)

    print("Visualized video:", VIDEO_OUTPUT)

    print("\nTRACKING FINISHED")


# ==============================
# 6. 程序入口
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

