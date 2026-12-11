
from pathlib import Path
import csv



BASE_DIR = Path(__file__).parent
MAPPING_FILE = BASE_DIR / "metadata" / "class_to_outlet.csv"


def load_mapping():
    """读取 YOLO 类别与电控字段映射。"""
    with open(MAPPING_FILE, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        mapping = {}

        for row in reader:
            class_id = int(row["class_id"])

            mapping[class_id] = {
                "name": row["class_name"],
                "fruit_type": int(row["fruit_type"]),
                "quality": int(row["quality"]),
                "outlet": int(row["outlet"]),
            }

    return mapping


CLASS_MAPPING = load_mapping()


def map_detection(class_id, fruit_valid=True, quality_valid=True):
    """
    YOLO 类别 ID 转换为电控协议字段。

    DATA[3]: 0 苹果，1 橙子
    DATA[4]: 0 好果，1 坏果
    DATA[5]: bit0 水果类别有效，bit1 品质有效

    expected_outlet 仅用于电脑端逻辑测试。
    """

    if class_id not in CLASS_MAPPING:
        return {
            "DATA[3]": 0,
            "DATA[4]": 0,
            "DATA[5]": 0,
            "expected_outlet": 0,
            "status": "INVALID_CLASS",
        }

    item = CLASS_MAPPING[class_id]

    # 设置有效标志位
    data5 = 0

    if fruit_valid:
        data5 |= 0b01

    if quality_valid:
        data5 |= 0b10

    # 无效字段不输出有效数值
    data3 = item["fruit_type"] if fruit_valid else 0
    data4 = item["quality"] if quality_valid else 0

    # 只有类别和品质都有效，才允许分拣
    if data5 == 0b11:
        outlet = item["outlet"]
        status = "VALID"
    else:
        outlet = 0
        status = "INCOMPLETE"

    return {
        "DATA[3]": data3,
        "DATA[4]": data4,
        "DATA[5]": data5,
        "expected_outlet": outlet,
        "status": status,
    }


def run_tests():

    print("========== 8 CLASS MAPPING TEST ==========")

    for class_id in sorted(CLASS_MAPPING):
        item = CLASS_MAPPING[class_id]
        result = map_detection(class_id)

        print(
            f"ID={class_id} "
            f"{item['name']:<17} "
            f"DATA[3]={result['DATA[3]']} "
            f"DATA[4]={result['DATA[4]']} "
            f"DATA[5]={result['DATA[5]']} "
            f"OUTLET={result['expected_outlet']}"
        )

        assert result["expected_outlet"] == item["outlet"]
        assert result["DATA[5]"] == 3

    print("\n========== VALIDITY FLAG TEST ==========")

    test_cases = [
        (True, True, 3, "VALID"),
        (True, False, 1, "INCOMPLETE"),
        (False, True, 2, "INCOMPLETE"),
        (False, False, 0, "INCOMPLETE"),
    ]

    for fruit_valid, quality_valid, expected_flag, expected_status in test_cases:

        result = map_detection(
            1,
            fruit_valid=fruit_valid,
            quality_valid=quality_valid,
        )

        assert result["DATA[5]"] == expected_flag
        assert result["status"] == expected_status

        print(
            f"fruit_valid={fruit_valid}, "
            f"quality_valid={quality_valid}, "
            f"DATA[5]={result['DATA[5]']}, "
            f"status={result['status']}"
        )

    print("\n========== UNKNOWN CLASS TEST ==========")

    result = map_detection(99)

    print(result)

    assert result["DATA[5]"] == 0
    assert result["expected_outlet"] == 0

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    run_tests()
