


import json
import math
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "deployment" / "test_results" / "tracking"

TRACKING_FILE = INPUT_DIR / "tracking_results.jsonl"
TASK_FILE = INPUT_DIR / "sorting_tasks.json"

OUTPUT_DIR = ROOT / "deployment" / "test_results" / "frontend_adapter"

SCHEMA_VERSION = "1.1"


# ============================================================
# 2. CLASS AND SORTING MAPPING
# class_id: fruit_type, maturity, quality_status,
#           DATA[3], DATA[4], expected_outlet
# ============================================================

CLASS_MAP = {
    0: ("apple", "overripe", "bad", 0, 1, 3),
    1: ("apple", "ripe", "good", 0, 0, 1),
    2: ("apple", "rotten", "bad", 0, 1, 3),
    3: ("apple", "unripe", "bad", 0, 1, 3),
    4: ("orange", "overripe", "bad", 1, 1, 3),
    5: ("orange", "ripe", "good", 1, 0, 2),
    6: ("orange", "rotten", "bad", 1, 1, 3),
    7: ("orange", "unripe", "bad", 1, 1, 3),
}


# ============================================================
# 3. LOAD INPUT DATA
# ============================================================

def load_jsonl(path):
    records = []
    errors = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as exc:
                errors.append({
                    "line": line_number,
                    "error": str(exc)
                })

    return records, errors


def load_tasks(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("sorting_tasks.json 必须是任务列表")

    return data


# ============================================================
# 4. VALIDATE DETECTION RECORD
# ============================================================

def validate_detection(record):
    required = [
        "frame_index",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "bbox_xyxy",
        "DATA[3]",
        "DATA[4]",
        "DATA[5]",
        "expected_outlet",
        "mapping_status",
        "task_eligible",
        "track_detection_count",
        "task_status",
    ]

    missing = [key for key in required if key not in record]

    if missing:
        return False, "MISSING_FIELDS:" + ",".join(missing)

    class_id = record["class_id"]

    if isinstance(class_id, bool) or not isinstance(class_id, int):
        return False, "INVALID_CLASS_ID_TYPE"

    if class_id not in CLASS_MAP:
        return False, "INVALID_CLASS_ID"

    fruit_type, maturity, quality_status, fruit_code, quality_code, outlet = (
        CLASS_MAP[class_id]
    )

    bbox = record["bbox_xyxy"]

    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, "INVALID_BBOX"

    try:
        coords = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return False, "NON_NUMERIC_BBOX"

    if not all(math.isfinite(value) for value in coords):
        return False, "NON_FINITE_BBOX"

    if coords[2] <= coords[0] or coords[3] <= coords[1]:
        return False, "INVALID_BBOX_GEOMETRY"

    try:
        confidence = float(record["confidence"])
    except (TypeError, ValueError):
        return False, "INVALID_CONFIDENCE"

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return False, "INVALID_CONFIDENCE"

    if record["DATA[3]"] != fruit_code:
        return False, "FRUIT_CODE_MISMATCH"

    if record["DATA[4]"] != quality_code:
        return False, "QUALITY_CODE_MISMATCH"

    if record["DATA[5]"] not in (0, 1, 2, 3):
        return False, "INVALID_VALIDITY_FLAG"

    if record["expected_outlet"] != outlet:
        return False, "EXPECTED_OUTLET_MISMATCH"

    return True, "VALID"


# ============================================================
# 5. CONVERT DETECTION EVENT
# ============================================================

def convert_detection(record):
    class_id = record["class_id"]

    fruit_type, maturity, quality_status, _, _, _ = CLASS_MAP[class_id]

    return {
        "event": "detection",
        "schema_version": SCHEMA_VERSION,

        "frame_index": record["frame_index"],

        "object": {
            "track_id": record["track_id"],
            "class_id": class_id,
            "class_name": record["class_name"],
            "fruit_type": fruit_type,
            "maturity": maturity,
            "quality_status": quality_status,
            "confidence": record["confidence"],
            "bbox_xyxy": record["bbox_xyxy"],
            "track_detection_count": record["track_detection_count"],
        },

        "sorting": {
            "fruit_type_code": record["DATA[3]"],
            "quality_code": record["DATA[4]"],
            "validity_flag": record["DATA[5]"],
            "expected_outlet": record["expected_outlet"],
            "mapping_status": record["mapping_status"],
            "task_eligible": record["task_eligible"],
            "task_status": record["task_status"],
        },

        # Detection events do not claim physical weighing
        # or actual sorting completion.
        "measurement": {
            "weight": {
                "value": None,
                "unit": "g",
                "status": "NOT_CONNECTED"
            }
        }
    }


# ============================================================
# 6. VALIDATE AND CONVERT FIFO TASK
# ============================================================

def convert_task(task):
    if not isinstance(task, dict):
        return None, "TASK_NOT_OBJECT"

    class_id = task.get("class_id")

    if isinstance(class_id, bool) or not isinstance(class_id, int):
        return None, "INVALID_CLASS_ID_TYPE"

    if class_id not in CLASS_MAP:
        return None, "INVALID_CLASS_ID"

    required = [
        "task_id",
        "track_id",
        "class_name",
        "confidence",
        "DATA[3]",
        "DATA[4]",
        "DATA[5]",
        "expected_outlet",
        "frame_index",
        "status",
    ]

    missing = [key for key in required if key not in task]

    if missing:
        return None, "MISSING_FIELDS:" + ",".join(missing)

    fruit_type, maturity, quality_status, fruit_code, quality_code, outlet = (
        CLASS_MAP[class_id]
    )

    if task["DATA[3]"] != fruit_code:
        return None, "FRUIT_CODE_MISMATCH"

    if task["DATA[4]"] != quality_code:
        return None, "QUALITY_CODE_MISMATCH"

    if task["DATA[5]"] not in (0, 1, 2, 3):
        return None, "INVALID_VALIDITY_FLAG"

    if task["expected_outlet"] != outlet:
        return None, "EXPECTED_OUTLET_MISMATCH"

    try:
        confidence = float(task["confidence"])
    except (TypeError, ValueError):
        return None, "INVALID_CONFIDENCE"

    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return None, "INVALID_CONFIDENCE"

    data = {
        **task,

        "fruit_type": fruit_type,
        "maturity": maturity,
        "quality_status": quality_status,

        # Expected outlet is a visual prediction,
        # not proof of physical execution.
        "expected_outlet": outlet,

        # No weighing device has supplied a measurement.
        "weight": {
            "value": None,
            "unit": "g",
            "status": "NOT_CONNECTED"
        },

        # No independent final-grade result is available.
        "final_grade": {
            "value": None,
            "status": "NOT_AVAILABLE"
        },

        # Physical hardware feedback has not been received.
        "actual_outlet": None,
        "sorting_success": None,
        "sorting_execution_status": "NOT_REPORTED",
    }

    return {
        "event": "sorting_task",
        "schema_version": SCHEMA_VERSION,
        "data": data,
    }, None


# ============================================================
# 7. MAIN ADAPTER
# ============================================================

def main():
    if not TRACKING_FILE.exists():
        raise FileNotFoundError(
            f"找不到检测记录：{TRACKING_FILE}"
        )

    if not TASK_FILE.exists():
        raise FileNotFoundError(
            f"找不到任务文件：{TASK_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_records, parse_errors = load_jsonl(TRACKING_FILE)
    raw_tasks = load_tasks(TASK_FILE)

    detection_events = []
    validation_errors = []

    for index, record in enumerate(raw_records, 1):
        valid, reason = validate_detection(record)

        if not valid:
            validation_errors.append({
                "record_index": index,
                "reason": reason,
            })
            continue

        detection_events.append(convert_detection(record))

    task_events = []
    invalid_tasks = []

    for index, task in enumerate(raw_tasks, 1):
        event, error = convert_task(task)

        if event is None:
            invalid_tasks.append({
                "task_index": index,
                "reason": error,
            })
            continue

        task_events.append(event)

    bundle = {
        "schema_version": SCHEMA_VERSION,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "summary": {
            "raw_detection_records": len(raw_records),
            "valid_detection_events": len(detection_events),
            "invalid_detection_records": len(validation_errors),
            "jsonl_parse_errors": len(parse_errors),

            "raw_tasks": len(raw_tasks),
            "valid_task_events": len(task_events),
            "invalid_tasks": len(invalid_tasks),
        },

        "data_source_status": {
            "vision": "AVAILABLE",
            "weight_measurement": "NOT_CONNECTED",
            "final_grade_assessment": "NOT_AVAILABLE",
            "hardware_sorting_feedback": "NOT_REPORTED",
        },

        "detection_events": detection_events,
        "sorting_task_events": task_events,
    }

    # Output 1: Detection events
    with open(
        OUTPUT_DIR / "frontend_detections.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            detection_events,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Output 2: FIFO sorting tasks
    with open(
        OUTPUT_DIR / "frontend_tasks.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            task_events,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Output 3: Complete data bundle
    with open(
        OUTPUT_DIR / "frontend_bundle.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            bundle,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Output 4: Validation report
    report = {
        "summary": bundle["summary"],
        "data_source_status": bundle["data_source_status"],
        "parse_errors": parse_errors,
        "validation_errors": validation_errors,
        "invalid_tasks": invalid_tasks,
    }

    with open(
        OUTPUT_DIR / "adapter_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== FRONTEND ADAPTER V1.1 ==========")
    print("Raw detections:", len(raw_records))
    print("Valid detections:", len(detection_events))
    print("Invalid detections:", len(validation_errors))
    print("JSONL parse errors:", len(parse_errors))

    print("Raw tasks:", len(raw_tasks))
    print("Valid tasks:", len(task_events))
    print("Invalid tasks:", len(invalid_tasks))

    print("\nData source status:")
    print(json.dumps(
        bundle["data_source_status"],
        ensure_ascii=False,
        indent=2
    ))

    print("\nOutput directory:", OUTPUT_DIR)
    print("FRONTEND ADAPTER FINISHED")


if __name__ == "__main__":
    main()
