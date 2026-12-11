def check_position_rules(detections, position_rules, image_size):
    image_width, image_height = image_size
    results = []

    for rule in position_rules:
        component = rule["component"]
        x_range = rule["x_range"]
        y_range = rule["y_range"]
        if (
            len(x_range) != 2
            or len(y_range) != 2
            or image_width <= 0
            or image_height <= 0
        ):
            raise ValueError(f"Invalid position rule for '{component}'.")

        component_detections = [
            item for item in detections if item["class_name"] == component
        ]
        if not component_detections:
            results.append({
                "rule": "POSITION",
                "component": component,
                "status": "FAIL",
                "message": f"Cannot verify the position of missing {component}."
            })
            continue

        for detection in component_detections:
            box = detection.get("bbox")
            if box is None or len(box) != 4:
                results.append({
                    "rule": "POSITION",
                    "component": component,
                    "status": "FAIL",
                    "message": f"Cannot verify {component} position without a bounding box."
                })
                continue

            center_x = ((box[0] + box[2]) / 2) / image_width
            center_y = ((box[1] + box[3]) / 2) / image_height
            valid = (
                x_range[0] <= center_x <= x_range[1]
                and y_range[0] <= center_y <= y_range[1]
            )
            results.append({
                "rule": "POSITION",
                "component": component,
                "status": "PASS" if valid else "FAIL",
                "center": [center_x, center_y],
                "message": (
                    f"{component} is in the configured position."
                    if valid
                    else (
                        f"{component} is misplaced at "
                        f"({center_x:.2f}, {center_y:.2f})."
                    )
                )
            })

    return results