import csv
import io
import json

from dashboard.inspection_history import (
    evaluate_manual_counts,
    export_inspections_csv,
    get_inspection,
    initialize_database,
    load_existing_report_inspections,
    list_inspections,
    save_inspection,
)


def build_record(observed_count):
    result = evaluate_manual_counts(
        [
            {
                "Component": "Screw",
                "Expected Count": 4,
                "Observed Count": observed_count,
            }
        ]
    )
    result.update(
        {
            "timestamp": "2026-12-10 12:00:00",
            "kit": "Screw Bag",
            "image_name": "sample.png",
            "image_dimensions": "32 × 32 px",
        }
    )
    return result


def test_manual_accept_and_reject():
    accepted = evaluate_manual_counts(
        [{"Component": "Screw", "Expected Count": 4, "Observed Count": 4}]
    )
    rejected = evaluate_manual_counts(
        [{"Component": "Screw", "Expected Count": 4, "Observed Count": 3}]
    )

    assert accepted["decision"] == "ACCEPT"
    assert accepted["missing"] == []
    assert rejected["decision"] == "REJECT"
    assert rejected["missing"] == [{"component": "Screw", "count": 1}]


def test_sqlite_history_persists_filters_and_exports_csv(tmp_path):
    database_path = tmp_path / "inspection_history.sqlite3"
    initialize_database(database_path)
    assert list_inspections(database_path) == []

    accepted = save_inspection(database_path, build_record(4))
    rejected = save_inspection(database_path, build_record(3))

    initialize_database(database_path)
    all_records = list_inspections(database_path)
    assert len(all_records) == 2
    assert {record["decision"] for record in all_records} == {"ACCEPT", "REJECT"}
    assert list_inspections(database_path, status="REJECT")[0]["inspection_id"] == (
        rejected["inspection_id"]
    )
    assert list_inspections(database_path, search="Screw")[0]["kit"] == "Screw Bag"
    assert len(list_inspections(database_path, kit="Screw Bag")) == 2
    assert get_inspection(database_path, accepted["inspection_id"])["decision"] == "ACCEPT"

    exported = list(csv.DictReader(io.StringIO(export_inspections_csv(all_records))))
    assert len(exported) == 2
    assert exported[0]["Inspection ID"]
    assert {row["Expected count"] for row in exported} == {"Screw: 4"}
    assert {row["Final status"] for row in exported} == {"ACCEPT", "REJECT"}


def test_existing_project_report_is_included_in_dashboard_history(tmp_path):
    report_path = tmp_path / "assembly_inspection_report.json"
    report_path.write_text(
        json.dumps({
            "inspection_results": [
                {
                    "Image": "sample_01",
                    "Category": "breakfast_box",
                    "Inspection Status": "PASS",
                    "Failed Rules": 0,
                    "Explanation": "All configured rules passed.",
                },
                {
                    "Image": "sample_02",
                    "Category": "breakfast_box",
                    "Inspection Status": "FAIL",
                    "Failed Rules": 1,
                    "Explanation": "A configured rule failed.",
                },
            ],
            "rule_violations": [
                {
                    "Image": "sample_02",
                    "Category": "breakfast_box",
                    "Rule": "Count Rule",
                    "Component": "Screw",
                    "Status": "FAIL",
                    "Explanation": "Missing one screw.",
                }
            ],
        }),
        encoding="utf-8",
    )

    records = load_existing_report_inspections(report_path)

    assert [record["final_status"] for record in records] == ["PASS", "FAIL"]
    assert records[0]["source"] == "Existing project report"
    assert records[1]["rule_failures"][0]["message"] == "Missing one screw."
