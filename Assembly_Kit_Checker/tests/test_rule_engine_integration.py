from ml.rule_engine.count_rules import check_count_rules
from ml.rule_engine.explanation import generate_explanation
from ml.rule_engine.pairing_rules import check_pairing_rules
from ml.rule_engine.position_rules import check_position_rules


def test_count_rules_report_unconfigured_extra_components():
    results = check_count_rules(
        [{"class_name": "washer"}],
        {"screw": 1},
    )

    assert [(result["component"], result["status"]) for result in results] == [
        ("screw", "FAIL"),
        ("washer", "FAIL"),
    ]
    assert "Missing 1 screw" in results[0]["message"]
    assert "Duplicate washer" in results[1]["message"]


def test_position_and_pairing_rules_use_real_detection_boxes():
    detections = [
        {"class_name": "left_part", "bbox": [10, 10, 30, 30]},
        {"class_name": "right_part", "bbox": [35, 10, 55, 30]},
    ]
    positions = check_position_rules(
        detections,
        [{"component": "left_part", "x_range": [0, 0.5], "y_range": [0, 0.5]}],
        (100, 100),
    )
    pairings = check_pairing_rules(
        detections,
        [{
            "component_a": "left_part",
            "component_b": "right_part",
            "relationship": "near",
            "max_distance": 30,
        }],
    )

    assert positions[0]["status"] == "PASS"
    assert pairings[0]["status"] == "PASS"
    assert generate_explanation([], positions, pairings) == [
        "All configured assembly rules passed."
    ]
