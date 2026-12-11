from collections import Counter


def check_count_rules(detections, expected_counts):
    detected_counts = Counter(
        item["class_name"] for item in detections
    )

    results = []

    for component in dict.fromkeys((*expected_counts.keys(), *detected_counts.keys())):
        expected = expected_counts.get(component, 0)
        actual = detected_counts.get(component, 0)

        if actual < expected:
            results.append({
                "rule": "COUNT",
                "component": component,
                "expected": expected,
                "actual": actual,
                "status": "FAIL",
                "message": f"Missing {expected - actual} {component} component(s)."
            })

        elif actual > expected:
            results.append({
                "rule": "COUNT",
                "component": component,
                "expected": expected,
                "actual": actual,
                "status": "FAIL",
                "message": f"Duplicate {component} component detected."
            })

        else:
            results.append({
                "rule": "COUNT",
                "component": component,
                "expected": expected,
                "actual": actual,
                "status": "PASS",
                "message": f"Correct number of {component} components."
            })

    return results