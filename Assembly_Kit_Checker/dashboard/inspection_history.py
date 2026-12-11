import csv
import io
import json
import sqlite3
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = PROJECT_ROOT / "outputs" / "inspection_history.sqlite3"
DEFAULT_REPORT = PROJECT_ROOT / "outputs" / "reports" / "assembly_inspection_report.json"


def _connect(database_path):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(database_path=DEFAULT_DATABASE):
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS dashboard_inspections (
                inspection_id TEXT PRIMARY KEY,
                inspected_at TEXT NOT NULL,
                kit_category TEXT NOT NULL,
                image_name TEXT NOT NULL,
                final_status TEXT NOT NULL,
                search_text TEXT NOT NULL,
                record_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_dashboard_inspections_time "
            "ON dashboard_inspections (inspected_at DESC)"
        )


def evaluate_manual_counts(rows):
    expected_counts = {}
    observed_counts = {}
    missing = []
    extra = []

    for row in rows:
        component = str(row["Component"]).strip()
        if not component:
            raise ValueError("Component names cannot be empty.")
        expected = int(row["Expected Count"])
        observed = int(row["Observed Count"])
        if expected < 0 or observed < 0:
            raise ValueError("Component counts cannot be negative.")
        expected_counts[component] = expected
        observed_counts[component] = observed
        if observed < expected:
            missing.append({"component": component, "count": expected - observed})
        elif observed > expected:
            extra.append({"component": component, "count": observed - expected})

    expected_summary = ", ".join(
        f"{component}: {count}" for component, count in expected_counts.items()
    )
    return {
        "decision": "REJECT" if missing or extra else "ACCEPT",
        "expected_counts": expected_counts,
        "observed_counts": observed_counts,
        "expected_count_summary": expected_summary,
        "missing": missing,
        "extra": extra,
    }


def save_inspection(database_path, record):
    initialize_database(database_path)
    saved_record = dict(record)
    inspection_id = str(saved_record.get("inspection_id") or uuid.uuid4())
    inspected_at = str(
        saved_record.get("timestamp")
        or saved_record.get("inspected_at")
        or ""
    )
    kit_category = str(
        saved_record.get("kit")
        or saved_record.get("kit_category")
        or "Unknown"
    )
    image_name = str(saved_record.get("image_name") or "Unknown")
    final_status = str(
        saved_record.get("decision")
        or saved_record.get("final_status")
        or "NOT_EVALUATED"
    )
    saved_record.update({
        "inspection_id": inspection_id,
        "timestamp": inspected_at,
        "kit": kit_category,
        "image_name": image_name,
        "decision": final_status,
        "final_status": final_status,
    })
    search_text = " ".join(
        (kit_category, image_name, json.dumps(saved_record, default=str))
    ).casefold()

    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO dashboard_inspections (
                inspection_id, inspected_at, kit_category, image_name,
                final_status, search_text, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                inspected_at,
                kit_category,
                image_name,
                final_status,
                search_text,
                json.dumps(saved_record, default=str),
            ),
        )
    return saved_record


def _decode_record(row):
    record = json.loads(row["record_json"])
    record.setdefault("inspection_id", row["inspection_id"])
    record.setdefault("timestamp", row["inspected_at"])
    record.setdefault("kit", row["kit_category"])
    record.setdefault("image_name", row["image_name"])
    record.setdefault("decision", row["final_status"])
    record.setdefault("final_status", row["final_status"])
    return record


def list_inspections(database_path=DEFAULT_DATABASE, status=None, search=None, kit=None):
    initialize_database(database_path)
    conditions = []
    parameters = []
    if status:
        conditions.append("upper(final_status) = upper(?)")
        parameters.append(status)
    if search:
        conditions.append("search_text LIKE ?")
        parameters.append(f"%{search.casefold()}%")
    if kit:
        conditions.append("upper(kit_category) = upper(?)")
        parameters.append(kit)
    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    with _connect(database_path) as connection:
        rows = connection.execute(
            f"SELECT * FROM dashboard_inspections {where_clause} "
            "ORDER BY inspected_at DESC, rowid DESC",
            parameters,
        ).fetchall()
    return [_decode_record(row) for row in rows]


def load_existing_report_inspections(report_path=DEFAULT_REPORT):
    path = Path(report_path)
    if not path.is_file():
        return []

    with path.open(encoding="utf-8") as file:
        report = json.load(file)
    rows = report.get("inspection_results", [])
    violations = report.get("rule_violations", [])
    if not isinstance(rows, list) or not isinstance(violations, list):
        raise ValueError(f"Existing inspection report has an invalid structure: {path}")

    records = []
    for index, row in enumerate(rows):
        status = row.get("Inspection Status")
        if status not in ("PASS", "FAIL"):
            continue
        image_name = str(row.get("Image") or f"record-{index + 1}")
        category = str(row.get("Category") or "Unknown")
        failed_rules = [
            {
                "rule": violation.get("Rule", ""),
                "component": violation.get("Component", ""),
                "message": violation.get("Explanation", ""),
                "status": "FAIL",
            }
            for violation in violations
            if (
                violation.get("Status") == "FAIL"
                and violation.get("Image") == image_name
                and violation.get("Category") == category
            )
        ]
        explanation = row.get("Explanation")
        explanations = (
            [item["message"] for item in failed_rules if item["message"]]
            or ([explanation] if status == "FAIL" and explanation else [])
        )
        records.append({
            "inspection_id": f"existing-report-{category}-{image_name}",
            "timestamp": "Existing project report",
            "kit": category,
            "image_name": image_name,
            "decision": status,
            "final_status": status,
            "source": "Existing project report",
            "surface_status": "NOT_RECORDED",
            "anomaly_score": None,
            "rules_status": "HISTORICAL",
            "rule_failures": failed_rules,
            "failed_rule_count": int(row.get("Failed Rules") or len(failed_rules)),
            "explanations": explanations,
        })
    return records


def get_inspection(database_path, inspection_id):
    initialize_database(database_path)
    with _connect(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM dashboard_inspections WHERE inspection_id = ?",
            (inspection_id,),
        ).fetchone()
    return _decode_record(row) if row else None


def export_inspections_csv(records):
    output = io.StringIO(newline="")
    fieldnames = [
        "Inspection ID",
        "Timestamp",
        "Kit",
        "Image",
        "Expected count",
        "Observed count",
        "Anomaly score",
        "Surface status",
        "Final status",
        "Defect details",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for record in records:
        expected_counts = record.get("expected_counts", {})
        observed_counts = record.get("observed_counts", {})
        component_counts = record.get("component_counts", {})
        expected_summary = record.get("expected_count_summary") or ", ".join(
            f"{name}: {count}" for name, count in expected_counts.items()
        )
        observed_summary = ", ".join(
            f"{name}: {count}" for name, count in observed_counts.items()
        )
        if not observed_summary and component_counts:
            observed_summary = ", ".join(
                f"{name}: {count}" for name, count in component_counts.items()
            )
        defects = record.get("explanations") or record.get("defect_details") or []
        writer.writerow({
            "Inspection ID": record.get("inspection_id", ""),
            "Timestamp": record.get("timestamp") or record.get("inspected_at", ""),
            "Kit": record.get("kit") or record.get("kit_category", ""),
            "Image": record.get("image_name", ""),
            "Expected count": expected_summary,
            "Observed count": observed_summary,
            "Anomaly score": record.get("anomaly_score", ""),
            "Surface status": record.get("surface_status", ""),
            "Final status": record.get("decision") or record.get("final_status", ""),
            "Defect details": "; ".join(map(str, defects)),
        })
    return output.getvalue()
