
from pathlib import Path
import json

from fruit_output_mapper import map_detection, CLASS_MAPPING
from fruit_task_manager import FruitTaskManager


def run_integrity_test():

    manager = FruitTaskManager()

    # 8种水果类别，按照类别ID逐一测试
    test_classes = list(range(8))

    expected_outlets = {
        0: 3,  # Apple_Overripe
        1: 1,  # Apple_Ripe
        2: 3,  # Apple_Rotten
        3: 3,  # Apple_Unripe
        4: 3,  # Orange_Overripe
        5: 2,  # Orange_Ripe
        6: 3,  # Orange_Rotten
        7: 3   # Orange_Unripe
    }

    print("========== TASK INTEGRITY TEST ==========")

    for index, class_id in enumerate(test_classes, start=1):

        mapping = map_detection(class_id)

        # 从类别映射表读取类别名称
        class_info = CLASS_MAPPING[class_id]

        class_name = (
            class_info.get("name")
            if isinstance(class_info, dict)
            else str(class_info)
        )

        record = {
            "track_id": index,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": 0.90,
            "DATA[3]": mapping["DATA[3]"],
            "DATA[4]": mapping["DATA[4]"],
            "DATA[5]": mapping["DATA[5]"],
            "expected_outlet": mapping["expected_outlet"],
            "frame_index": index,
            "task_eligible": mapping["DATA[5]"] == 3
        }

        result = manager.submit_detection(record)

        print(
            f"{class_name} | "
            f"Outlet={mapping['expected_outlet']} | "
            f"Task={result}"
        )

        assert result == "CREATED"
        assert mapping["expected_outlet"] == expected_outlets[class_id]

    print("\n========== FIELD VERIFICATION ==========")

    tasks = manager.get_queue_snapshot()

    required_fields = [
        "task_id",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "DATA[3]",
        "DATA[4]",
        "DATA[5]",
        "expected_outlet",
        "frame_index",
        "created_at",
        "status"
    ]

    for task in tasks:

        missing = [
            field for field in required_fields
            if field not in task
        ]

        assert not missing, (
            f"Task {task['task_id']} missing: {missing}"
        )

        assert task["DATA[5]"] == 3
        assert task["status"] == "PENDING"

        print(
            f"Task {task['task_id']} | "
            f"{task['class_name']} | "
            f"Fruit={task['DATA[3]']} | "
            f"Quality={task['DATA[4]']} | "
            f"Outlet={task['expected_outlet']} | "
            f"Status={task['status']}"
        )

    # 检查任务数量及ID连续性
    assert len(tasks) == 8
    assert [t["task_id"] for t in tasks] == list(range(1, 9))

    print("\n========== JSON EXPORT TEST ==========")

    output = (
        Path(__file__).parent
        / "test_results"
        / "task_integrity_test.json"
    )

    manager.export_json(output)

    with open(output, "r", encoding="utf-8") as f:
        saved_tasks = json.load(f)

    assert len(saved_tasks) == 8
    assert saved_tasks == manager.tasks

    print("JSON export:", output)
    print("Saved tasks:", len(saved_tasks))

    print("\nALL TASK INTEGRITY TESTS PASSED")


if __name__ == "__main__":
    run_integrity_test()
