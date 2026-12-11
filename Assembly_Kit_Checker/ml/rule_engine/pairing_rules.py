import math


def check_pairing_rules(detections, pairing_rules):
    results = []

    for rule in pairing_rules:
        component_a = rule["component_a"]
        component_b = rule["component_b"]

        parts_a = [
            item for item in detections
            if item["class_name"] == component_a
        ]

        parts_b = [
            item for item in detections
            if item["class_name"] == component_b
        ]

        if not parts_a or not parts_b:
            results.append({
                "rule": "PAIRING",
                "components": [component_a, component_b],
                "status": "FAIL",
                "message": f"Required pair {component_a} and {component_b} is incomplete."
            })
            continue

        if rule.get("relationship") == "near":
            max_distance = rule.get("max_distance", 100)

            valid_pair = False

            for part_a in parts_a:
                for part_b in parts_b:
                    if "bbox" not in part_a or "bbox" not in part_b:
                        continue
                    box_a = part_a["bbox"]
                    box_b = part_b["bbox"]

                    center_a = (
                        (box_a[0] + box_a[2]) / 2,
                        (box_a[1] + box_a[3]) / 2
                    )

                    center_b = (
                        (box_b[0] + box_b[2]) / 2,
                        (box_b[1] + box_b[3]) / 2
                    )

                    distance = math.dist(center_a, center_b)

                    if distance <= max_distance:
                        valid_pair = True
                        break

                if valid_pair:
                    break

            if not any("bbox" in item for item in parts_a) or not any(
                "bbox" in item for item in parts_b
            ):
                results.append({
                    "rule": "PAIRING",
                    "components": [component_a, component_b],
                    "status": "FAIL",
                    "message": (
                        f"Pairing distance for {component_a} and {component_b} "
                        "cannot be checked because bounding boxes are unavailable."
                    )
                })
                continue

            status = "PASS" if valid_pair else "FAIL"

            message = (
                f"{component_a} and {component_b} are correctly paired."
                if valid_pair else
                f"{component_a} and {component_b} are not within the required distance."
            )

        else:
            status = "PASS"
            message = f"Both {component_a} and {component_b} are present."

        results.append({
            "rule": "PAIRING",
            "components": [component_a, component_b],
            "status": status,
            "message": message
        })

    return results