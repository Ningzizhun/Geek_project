
import random

from fruit_output_mapper import map_detection
from fruit_task_manager import FruitTaskManager


# YOLO类别ID：8种水果状态
TEST_CLASSES = [
    1,  # Apple_Ripe
    2,  # Apple_Rotten
    3,  # Apple_Unripe
    0,  # Apple_Overripe
    5,  # Orange_Ripe
    6,  # Orange_Rotten
    7,  # Orange_Unripe
    4,  # Orange_Overripe
]


def run_random_test():

    random.seed(42)

    manager = FruitTaskManager()

    # 随机生成20颗水果，允许相同类别连续出现
    sequence = [
        random.choice(TEST_CLASSES)
        for _ in range(20)
    ]

    print("========== RANDOM MIXED FRUITS ==========")

    expected_order = []

    for index, class_id in enumerate(sequence, start=1):

        mapping = map_detection(class_id)

        record = {
            "track_id": index,
            "class_id": class_id,
            "class_name": mapping.get("status"),
            "confidence": 0.90,
            "DATA[3]": mapping["DATA[3]"],
            "DATA[4]": mapping["DATA[4]"],
            "DATA[5]": mapping["DATA[5]"],
            "expected_outlet": mapping["expected_outlet"],
            "frame_index": index,
            "task_eligible": (
                mapping["DATA[5]"] == 3
                and mapping["expected_outlet"] in (1, 2, 3)
            )
        }

        status = manager.submit_detection(record)

        print(
            f"Fruit {index:02d} | "
            f"Class ID={class_id} | "
            f"Outlet={mapping['expected_outlet']} | "
            f"Task={status}"
        )

        if status == "CREATED":
            expected_order.append(index)

    print("\n========== FIFO VERIFICATION ==========")

    actual_order = [
        task["track_id"]
        for task in manager.get_queue_snapshot()
    ]

    print("Expected order:", expected_order)
    print("Actual order:  ", actual_order)

    assert actual_order == expected_order

    print("\n========== DUPLICATE VERIFICATION ==========")

    first_class = sequence[0]
    mapping = map_detection(first_class)

    duplicate_record = {
        "track_id": 1,
        "class_id": first_class,
        "class_name": "DUPLICATE_TEST",
        "confidence": 0.90,
        "DATA[3]": mapping["DATA[3]"],
        "DATA[4]": mapping["DATA[4]"],
        "DATA[5]": mapping["DATA[5]"],
        "expected_outlet": mapping["expected_outlet"],
        "task_eligible": True
    }

    duplicate_status = manager.submit_detection(
        duplicate_record
    )

    print("Duplicate result:", duplicate_status)

    assert duplicate_status == "DUPLICATE"

    print("\nALL RANDOM MIXED TESTS PASSED")


if __name__ == "__main__":
    run_random_test()
