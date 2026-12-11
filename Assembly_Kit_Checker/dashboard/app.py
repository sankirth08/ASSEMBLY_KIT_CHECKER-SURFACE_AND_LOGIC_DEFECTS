import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.inspection_service import (
    RULE_CONFIG_PATH,
    YOLO_MODEL_PATH,
    get_product_categories,
    run_inspection,
    save_uploaded_image,
)
from dashboard.inspection_history import (
    export_inspections_csv,
    list_inspections,
    load_existing_report_inspections,
)


st.set_page_config(
    page_title="Assembly Kit Checker",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { --navy:#0b1528; --panel:#111f35; --blue:#2684ff; --line:#263650; }
    .stApp { background:linear-gradient(145deg,#08111f 0%,#0d192b 55%,#101d31 100%); color:#edf4ff; }
    [data-testid="stSidebar"] { background:#091323; border-right:1px solid #1e3049; }
    [data-testid="stSidebar"] * { color:#dce8f8; }
    h1,h2,h3 { color:#f2f7ff; letter-spacing:-.02em; }
    [data-testid="stMetric"] { background:#111f35; border:1px solid #263650; padding:16px 18px; border-radius:12px; }
    [data-testid="stMetricLabel"] { color:#8fa4c1; }
    [data-testid="stMetricValue"] { color:#f6f9ff; }
    .hero { padding:28px 30px; border:1px solid #263650; border-radius:16px;
        background:linear-gradient(115deg,#112544,#102035 68%,#132b49); margin-bottom:18px; }
    .hero-kicker { color:#70aaff; text-transform:uppercase; font-weight:700; font-size:.78rem; letter-spacing:.14em; }
    .hero p { color:#aebfd5; margin-bottom:0; max-width:860px; }
    .status-pass { color:#33d69f; font-weight:700; }
    .status-fail { color:#ff707b; font-weight:700; }
    .status-incomplete { color:#ffc766; font-weight:700; }
    div[data-testid="stDataFrame"] { border:1px solid #263650; border-radius:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _records():
    return list_inspections() + load_existing_report_inspections()


def _status_badge(status):
    styles = {
        "PASS": "status-pass",
        "ACCEPT": "status-pass",
        "FAIL": "status-fail",
        "REJECT": "status-fail",
    }
    return f'<span class="{styles.get(status, "status-incomplete")}">{status}</span>'


def _render_header(kicker, title, description):
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">{kicker}</div>
          <h1>{title}</h1>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_home():
    _render_header(
        "Manufacturing quality • AI inspection",
        "Assembly Kit Checker",
        "A single inspection workspace for surface anomalies, component verification, "
        "and configurable assembly rules.",
    )
    records = _records()
    statuses = [record.get("final_status", "INCOMPLETE") for record in records]
    passed = sum(status in ("PASS", "ACCEPT") for status in statuses)
    failed = sum(status in ("FAIL", "REJECT") for status in statuses)
    surface_defects = sum(
        record.get("surface_status") == "ANOMALY" for record in records
    )
    assembly_defects = sum(
        record.get("failed_rule_count", len(record.get("rule_failures", [])))
        for record in records
    )
    metrics = st.columns(5)
    for column, label, value in zip(
        metrics,
        (
            "TOTAL INSPECTIONS",
            "PASSED",
            "FAILED",
            "SURFACE DEFECTS",
            "ASSEMBLY DEFECTS",
        ),
        (len(records), passed, failed, surface_defects, assembly_defects),
    ):
        column.metric(label, value)

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Inspection history")
        if records:
            history = pd.DataFrame(records)
            display_columns = [
                column
                for column in (
                    "timestamp",
                    "source",
                    "kit",
                    "image_name",
                    "surface_status",
                    "final_status",
                )
                if column in history.columns
            ]
            st.dataframe(
                history[display_columns],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No dashboard inspections have been recorded yet.")
    with right:
        st.subheader("Inspection outcomes")
        if records:
            distribution = (
                pd.Series(statuses)
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Inspections")
            )
            chart = px.pie(
                distribution,
                names="Status",
                values="Inspections",
                hole=0.62,
                color="Status",
                color_discrete_map={
                    "PASS": "#21c997",
                    "ACCEPT": "#21c997",
                    "FAIL": "#ff6470",
                    "REJECT": "#ff6470",
                    "INCOMPLETE": "#f0b858",
                },
            )
            chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f8",
                margin=dict(t=10, b=10, l=10, r=10),
                legend_title_text="",
            )
            st.plotly_chart(chart, width="stretch")
        else:
            st.caption("Outcome charts populate from completed dashboard inspections.")

    if records:
        st.subheader("Defect distribution")
        defect_counts = {}
        for record in records:
            for explanation in record.get("explanations", []):
                if explanation:
                    defect_counts[explanation] = defect_counts.get(explanation, 0) + 1
        if defect_counts:
            defects = pd.DataFrame(
                [{"Finding": name, "Occurrences": count} for name, count in defect_counts.items()]
            ).sort_values("Occurrences", ascending=True)
            chart = px.bar(
                defects,
                x="Occurrences",
                y="Finding",
                orientation="h",
                color_discrete_sequence=["#2684ff"],
            )
            chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#dce8f8",
                margin=dict(t=10, b=10, l=10, r=10),
            )
            st.plotly_chart(chart, width="stretch")
        else:
            st.caption("No defects have been recorded.")


def _render_inspection():
    _render_header(
        "Image inspection",
        "Run an assembly inspection",
        "Upload a production image to run available model inference and configured "
        "assembly checks. Missing models are reported; predictions are never substituted.",
    )
    categories = get_product_categories()
    if not categories:
        st.error("No product categories were found in data/raw or ml/artifacts.")
        return

    left, right = st.columns([1, 1])
    with left:
        uploaded_file = st.file_uploader(
            "Assembly image",
            type=["jpg", "jpeg", "png"],
            help="JPG, JPEG, or PNG; maximum 10 MB.",
        )
        category = st.selectbox("Product category", categories)
    if uploaded_file:
        try:
            preview = Image.open(uploaded_file).convert("RGB")
            with right:
                st.image(preview, caption=uploaded_file.name, width="stretch")
        except (UnidentifiedImageError, OSError) as error:
            st.error(f"Invalid image upload: {error}")
            return

    if st.button("RUN INSPECTION", type="primary", disabled=uploaded_file is None):
        uploaded_file.seek(0)
        try:
            image_path = save_uploaded_image(uploaded_file.getvalue(), uploaded_file.name)
            progress_bar = st.progress(0)
            progress_message = st.empty()

            def update_progress(message, value):
                progress_bar.progress(int(value * 100))
                progress_message.caption(message)

            result = run_inspection(
                image_path,
                category,
                image_name=uploaded_file.name,
                progress_callback=update_progress,
            )
            st.session_state["latest_inspection"] = result
            st.success("Inspection run completed; check each model and rule status below.")
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Inspection could not be completed: {error}")

    result = st.session_state.get("latest_inspection")
    if result:
        st.divider()
        st.subheader("Latest inspection")
        st.markdown(
            f"Final status: {_status_badge(result['final_status'])}",
            unsafe_allow_html=True,
        )
        st.caption(
            f"{result['kit']} · {result['image_name']} · {result['timestamp']}"
        )
        _render_result_summary(result)


def _render_result_summary(result):
    surface_status = result.get("surface_status")
    surface_gate = (
        "PASS" if surface_status == "NORMAL"
        else "FAIL" if surface_status == "ANOMALY"
        else "NOT EVALUATED"
    )
    component_status = (
        "READY" if result.get("component_status") == "AVAILABLE"
        else "UNAVAILABLE"
    )
    if result.get("rules_status") == "ERROR":
        rules_status = "ERROR"
    elif result.get("rules_configured"):
        rules_status = "FAIL" if result.get("rule_failures") else "PASS"
    else:
        rules_status = "UNCONFIGURED"
    stage_columns = st.columns(4)
    for column, label, status in zip(
        stage_columns,
        ("Surface gate", "Component model", "Assembly rules", "Final result"),
        (surface_gate, component_status, rules_status, result["final_status"]),
    ):
        column.markdown(f"**{label}**")
        column.markdown(_status_badge(status), unsafe_allow_html=True)

    metrics = st.columns(3)
    score = result.get("anomaly_score")
    metrics[0].metric("Anomaly score", f"{score:.3f}" if score is not None else "N/A")
    metrics[1].metric("Components detected", sum(result.get("component_counts", {}).values()))
    metrics[2].metric("Failed assembly rules", len(result.get("rule_failures", [])))
    if result["final_status"] == "INCOMPLETE":
        st.info(
            "A PASS at the surface gate means PatchCore found no anomaly. "
            "The overall inspection remains incomplete until component detection "
            "and configured assembly rules are available."
        )
    if result.get("explanations"):
        for explanation in result["explanations"]:
            st.warning(explanation)
    else:
        st.info("No rule explanations were generated.")


def _render_surface():
    _render_header(
        "Surface anomaly detection",
        "Surface inspection",
        "PatchCore score, threshold status, anomaly heatmap, and highlighted regions.",
    )
    result = st.session_state.get("latest_inspection")
    if not result:
        st.info("Run an image inspection first.")
        return
    if result.get("surface_result") is None:
        st.error(result.get("surface_error") or "PatchCore inference is unavailable.")
        return

    image_path = Path(result["image_path"])
    heatmap_path = Path(result["anomaly_heatmap"])
    original_col, heatmap_col = st.columns(2)
    if image_path.is_file():
        original_col.image(str(image_path), caption="Original image", width="stretch")
    if heatmap_path.is_file():
        heatmap_col.image(str(heatmap_path), caption="PatchCore anomaly overlay", width="stretch")

    score_col, threshold_col, status_col = st.columns(3)
    score_col.metric("Anomaly score", f"{result['anomaly_score']:.4f}")
    threshold = result.get("anomaly_threshold")
    threshold_col.metric("Configured threshold", f"{threshold:.4f}" if threshold is not None else "Not configured")
    status_col.markdown(
        f"### Status<br>{_status_badge(result['surface_status'])}",
        unsafe_allow_html=True,
    )
    regions = result.get("anomaly_regions", [])
    st.subheader("Suspicious regions")
    if regions:
        st.dataframe(pd.DataFrame(regions), width="stretch", hide_index=True)
    elif threshold is None:
        st.info("No regional threshold is available for this category.")
    else:
        st.info("No image regions crossed the configured anomaly threshold.")


def _render_components():
    _render_header(
        "Component detection",
        "Detected components",
        "YOLO class labels, confidence values, bounding boxes, and annotated image.",
    )
    result = st.session_state.get("latest_inspection")
    if not result:
        st.info("Run an image inspection first.")
        return
    if result.get("component_status") != "AVAILABLE":
        st.error(result.get("component_error") or "YOLO model is unavailable.")
        return
    image_path = result.get("component_visualization")
    if image_path and Path(image_path).is_file():
        st.image(image_path, caption="YOLO detections", width="stretch")
    detections = result.get("detections", [])
    st.metric("Detected component count", len(detections))
    if detections:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Component": item["class_name"],
                        "Confidence": round(item["confidence"], 4),
                        "Bounding box (x1, y1, x2, y2)": item["bbox"],
                    }
                    for item in detections
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("YOLO ran successfully but returned an empty detection set.")


def _render_rules():
    _render_header(
        "Assembly rule validation",
        "Kit completeness and logic",
        "Count, position, and pairing checks are evaluated only against explicit "
        "rules configured for the selected category.",
    )
    result = st.session_state.get("latest_inspection")
    if not result:
        st.info("Run an image inspection first.")
        return
    if result.get("rules_status") == "UNCONFIGURED":
        st.warning(
            "No assembly rules are configured for this category. "
            f"Add expected_counts, pairing_rules, or position_rules in "
            f"{Path(RULE_CONFIG_PATH).relative_to(PROJECT_ROOT)}."
        )
    elif result.get("rules_status") == "ERROR":
        st.error(result.get("rules_error"))
    if result.get("component_status") != "AVAILABLE":
        st.info("Rule checks require YOLO detections; component inference is unavailable.")
        return

    rules = (
        result.get("count_results", [])
        + result.get("position_results", [])
        + result.get("pairing_results", [])
    )
    if rules:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rule": item.get("rule", ""),
                        "Component(s)": item.get("component")
                        or " + ".join(item.get("components", [])),
                        "Expected": item.get("expected", ""),
                        "Actual": item.get("actual", ""),
                        "Status": item.get("status", ""),
                        "Explanation": item.get("message", ""),
                    }
                    for item in rules
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    elif result.get("rules_status") != "ERROR":
        st.info("No checks were executed because no rules are configured.")
    if result.get("explanations"):
        st.subheader("Inspection explanations")
        for explanation in result["explanations"]:
            st.write(f"- {explanation}")


def _render_reports():
    _render_header(
        "Inspection reports",
        "History and exports",
        "Review recorded inspection outcomes and download the complete history as JSON or CSV.",
    )
    records = _records()
    if not records:
        st.info("No inspection reports have been recorded yet.")
    else:
        display_rows = []
        for record in records:
            display_rows.append({
                "Inspection ID": record.get("inspection_id"),
                "Timestamp": record.get("timestamp"),
                "Source": record.get("source", "Live inspection"),
                "Category": record.get("kit"),
                "Image": record.get("image_name"),
                "Status": record.get("final_status"),
                "Anomaly score": record.get("anomaly_score"),
                "Surface": record.get("surface_status"),
                "Defect details": "; ".join(record.get("explanations", [])),
            })
        st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)
    json_bytes = json.dumps(records, indent=2, default=str).encode("utf-8")
    csv_bytes = export_inspections_csv(records).encode("utf-8")
    json_col, csv_col = st.columns(2)
    json_col.download_button(
        "Download JSON report",
        data=json_bytes,
        file_name="assembly_inspection_report.json",
        mime="application/json",
        width="stretch",
    )
    csv_col.download_button(
        "Download CSV report",
        data=csv_bytes,
        file_name="assembly_inspection_report.csv",
        mime="text/csv",
        width="stretch",
    )


def _render_models():
    _render_header(
        "Model information",
        "Inference readiness",
        "Model, artifact, dataset, annotation, and device status from the current workspace.",
    )
    categories = get_product_categories()
    patchcore_artifacts = []
    for category in categories:
        pickle_path = PROJECT_ROOT / "ml" / "artifacts" / f"patchcore_{category}.pkl"
        numpy_path = PROJECT_ROOT / "ml" / "artifacts" / f"{category}_memory_bank.npy"
        if pickle_path.is_file():
            patchcore_artifacts.append((category, pickle_path))
        elif numpy_path.is_file():
            patchcore_artifacts.append((category, numpy_path))
    yolo_exists = YOLO_MODEL_PATH.is_file()
    ultralytics_installed = importlib.util.find_spec("ultralytics") is not None
    annotation_file = PROJECT_ROOT / "data" / "annotations" / "data.yaml"
    rules_file = Path(RULE_CONFIG_PATH)

    st.subheader("PatchCore")
    if patchcore_artifacts:
        st.success(f"Available memory banks: {len(patchcore_artifacts)}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Category": category,
                        "Status": "AVAILABLE",
                        "Model path": str(path),
                    }
                    for category, path in patchcore_artifacts
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.error("No PatchCore memory banks are available.")
    st.caption(
        "Train from project root: "
        "`python -m ml.anomaly_detection.train_patchcore --category <category>`"
    )

    st.subheader("YOLO component detector")
    st.write(f"Ultralytics package: {'installed' if ultralytics_installed else 'missing'}")
    st.write(f"Trained model: {'available' if yolo_exists else 'missing'}")
    st.code(str(YOLO_MODEL_PATH), language=None)
    if not yolo_exists:
        st.warning(
            "Component inference is unavailable until annotated images, "
            f"{annotation_file.relative_to(PROJECT_ROOT)}, and trained weights exist. "
            "After preparing labels, run `python -m ml.component_detection.train_detector`."
        )
    st.write(
        f"YOLO annotations: {'present' if annotation_file.is_file() else 'missing'}"
    )
    st.write(f"Assembly rule file: {'present' if rules_file.is_file() else 'missing'}")

    st.subheader("Runtime")
    st.write(f"Device: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}")
    st.write(f"PatchCore inference: {'ready' if patchcore_artifacts else 'unavailable'}")
    st.write(
        f"YOLO inference: {'ready' if yolo_exists and ultralytics_installed else 'unavailable'}"
    )
    st.write("Training status: weights and annotation readiness are shown above.")


PAGES = {
    "Home Dashboard": _render_home,
    "Image Inspection": _render_inspection,
    "Surface Defect Detection": _render_surface,
    "Component Detection": _render_components,
    "Assembly Rule Validation": _render_rules,
    "Inspection Reports": _render_reports,
    "Model Information": _render_models,
}

with st.sidebar:
    st.markdown("## 🏭 Assembly QA")
    st.caption("AI INSPECTION CONSOLE")
    selected_page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Live local workspace")
    st.caption("PatchCore · YOLO · Assembly rules")

PAGES[selected_page]()
