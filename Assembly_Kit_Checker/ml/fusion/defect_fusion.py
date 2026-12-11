def final_inspection(
    anomaly_score,
    count_error,
    position_error,
    pairing_error
):

    if (
        anomaly_score > 0.5
        or count_error
        or position_error
        or pairing_error
    ):
        return "REJECT"

    return "ACCEPT"