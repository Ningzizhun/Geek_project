
from fruit_output_mapper import map_detection, CLASS_MAPPING


# 电控组已确认的业务字段映射
EXPECTED = {
    0: {"name": "Apple_Overripe",  "fruit": 0, "quality": 1, "outlet": 3},
    1: {"name": "Apple_Ripe",      "fruit": 0, "quality": 0, "outlet": 1},
    2: {"name": "Apple_Rotten",    "fruit": 0, "quality": 1, "outlet": 3},
    3: {"name": "Apple_Unripe",    "fruit": 0, "quality": 1, "outlet": 3},
    4: {"name": "Orange_Overripe", "fruit": 1, "quality": 1, "outlet": 3},
    5: {"name": "Orange_Ripe",     "fruit": 1, "quality": 0, "outlet": 2},
    6: {"name": "Orange_Rotten",  "fruit": 1, "quality": 1, "outlet": 3},
    7: {"name": "Orange_Unripe",  "fruit": 1, "quality": 1, "outlet": 3},
}


def test_all_eight_classes():
    print("\n========== 8 CLASS PROTOCOL TEST ==========")

    assert set(CLASS_MAPPING.keys()) == set(range(8))

    for class_id, expected in EXPECTED.items():
        result = map_detection(class_id)

        assert CLASS_MAPPING[class_id]["name"] == expected["name"]
        assert result["DATA[3]"] == expected["fruit"]
        assert result["DATA[4]"] == expected["quality"]
        assert result["DATA[5]"] == 3
        assert result["expected_outlet"] == expected["outlet"]
        assert result["status"] == "VALID"

        print(
            f"PASS | {expected['name']} | "
            f"DATA[3]={result['DATA[3]']} | "
            f"DATA[4]={result['DATA[4]']} | "
            f"DATA[5]={result['DATA[5]']} | "
            f"OUTLET={result['expected_outlet']}"
        )


def test_validity_flags():
    print("\n========== VALIDITY FLAG TEST ==========")

    cases = [
        (True, True, 3, 0, 0, 1),
        (True, False, 1, 0, 0, 0),
        (False, True, 2, 0, 0, 0),
        (False, False, 0, 0, 0, 0),
    ]

    for fruit_valid, quality_valid, flag, fruit, quality, outlet in cases:
        result = map_detection(
            1,
            fruit_valid=fruit_valid,
            quality_valid=quality_valid,
        )

        assert result["DATA[3]"] == fruit
        assert result["DATA[4]"] == quality
        assert result["DATA[5]"] == flag
        assert result["expected_outlet"] == outlet

        if flag == 3:
            assert result["status"] == "VALID"
        else:
            assert result["status"] == "INCOMPLETE"

        print(
            f"PASS | fruit_valid={fruit_valid} | "
            f"quality_valid={quality_valid} | "
            f"DATA[5]={flag} | OUTLET={outlet}"
        )


def test_unknown_class():
    print("\n========== UNKNOWN CLASS TEST ==========")

    result = map_detection(99)

    assert result["DATA[3]"] == 0
    assert result["DATA[4]"] == 0
    assert result["DATA[5]"] == 0
    assert result["expected_outlet"] == 0
    assert result["status"] == "INVALID_CLASS"

    print("PASS | Unknown class cannot trigger sorting")


def test_output_field_names():
    print("\n========== OUTPUT FIELD TEST ==========")

    result = map_detection(1)

    required_fields = {
        "DATA[3]",
        "DATA[4]",
        "DATA[5]",
        "expected_outlet",
        "status",
    }

    assert required_fields.issubset(result.keys())

    print("PASS | Required business fields exist")


def run_all_tests():
    test_all_eight_classes()
    test_validity_flags()
    test_unknown_class()
    test_output_field_names()

    print("\n========================================")
    print("ALL ELECTRICAL BUSINESS-FIELD TESTS PASSED")
    print("========================================")


if __name__ == "__main__":
    run_all_tests()
