def generate_explanation(count_results, position_results, pairing_results):
    explanations = []

    for result_group in (count_results, position_results, pairing_results):
        if isinstance(result_group, dict):
            entries = result_group.values()
        else:
            entries = result_group

        for result in entries:
            if isinstance(result, dict):
                if result.get("status") == "FAIL":
                    explanations.append(
                        result.get("message")
                        or result.get("reason")
                        or "An assembly rule failed."
                    )
            elif isinstance(result, str) and "FAIL" in result.upper():
                explanations.append(result)

    if not explanations:
        explanations.append("All configured assembly rules passed.")
    return explanations