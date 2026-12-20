"""
TerraCycle AI — Intelligent Waste Quality & Recycling Assistant
Streamlit Web Dashboard tuned directly to the project Problem Statement.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from analyzer import (
    CATEGORY_COLORS_HEX,
    CORE_CATEGORIES,
    PROBLEM_STATEMENT,
    BatchAnalysis,
    Detection,
    analyze_batch,
    assess_surface_contamination,
    draw_annotated_image,
    map_label_to_category,
    simulate_selected_interventions,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "sample_inputs"
RESULTS_DIR = BASE_DIR / "Results"

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TerraCycle AI — Waste Quality & Recycling Assistant",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .tc-hero {
        background: linear-gradient(120deg, #064e3b 0%, #047857 52%, #0d9488 100%);
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.0rem;
        box-shadow: 0 6px 20px rgba(6, 78, 59, 0.18);
    }
    .tc-hero h1 {
        margin: 0;
        font-size: 1.82rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .tc-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        color: #d1fae5;
    }
    .tc-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .tc-card-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.22rem;
    }
    .tc-card-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }
    .tc-card-sub {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.24rem;
    }
    .tc-grade {
        display: inline-block;
        padding: 0.16rem 0.56rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-left: 0.4rem;
        vertical-align: middle;
    }
    .grade-A { background: #dcfce7; color: #166534; }
    .grade-B { background: #dbeafe; color: #1e40af; }
    .grade-C { background: #fef3c7; color: #92400e; }
    .grade-D { background: #ffedd5; color: #9a3412; }
    .grade-F { background: #fee2e2; color: #991b1b; }
    .grade-NA { background: #e2e8f0; color: #334155; }
    .verdict-ACCEPTED { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .verdict-CONDITIONAL { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
    .verdict-REJECTED { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .verdict-NA { background: #e2e8f0; color: #334155; border: 1px solid #cbd5e1; }
    .tc-decision {
        border-radius: 11px;
        padding: 0.9rem 1.15rem;
        margin: 0.5rem 0 0.85rem 0;
        font-size: 0.93rem;
        line-height: 1.48;
    }
    .tc-rec {
        border-radius: 10px;
        padding: 0.82rem 1.0rem;
        margin-bottom: 0.62rem;
        border-left: 5px solid #0d9488;
        background: #f8fafc;
        color: #0f172a;
    }
    .tc-rec-high { border-left-color: #dc2626; background: #fef2f2; }
    .tc-rec-medium { border-left-color: #d97706; background: #fffbeb; }
    .tc-rec-low { border-left-color: #16a34a; background: #f0fdf4; }
    .tc-rec-title { font-weight: 700; font-size: 0.94rem; margin-bottom: 0.16rem; }
    .tc-rec-detail { font-size: 0.85rem; color: #334155; }
    .tc-rec-meta { font-size: 0.78rem; color: #475569; margin-top: 0.28rem; }
    .tc-badge {
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.11rem 0.44rem;
        border-radius: 5px;
        margin-right: 0.4rem;
        letter-spacing: 0.03em;
    }
    .badge-high { background: #dc2626; color: #ffffff; }
    .badge-medium { background: #d97706; color: #ffffff; }
    .badge-low { background: #16a34a; color: #ffffff; }
    .tc-compare {
        border-radius: 11px;
        padding: 0.95rem 1.1rem;
        height: 100%;
        border: 1px solid #e2e8f0;
        background: #f8fafc;
        color: #0f172a;
    }
    .tc-compare-ai {
        border: 1px solid #6ee7b7;
        background: #ecfdf5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers: Model Discovery, Cached Loading & Inference
# ---------------------------------------------------------------------------

def discover_weights() -> List[Path]:
    found: List[Path] = []
    for folder in (MODELS_DIR, BASE_DIR):
        if folder.exists():
            for pt in sorted(folder.glob("*.pt")):
                if pt not in found:
                    found.append(pt)
    return found


def discover_samples() -> List[Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


@st.cache_resource(show_spinner="Loading YOLOv8n model weights...")
def load_yolo_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def run_inference_on_batch(
    model: YOLO,
    images: List[Tuple[str, Image.Image]],
    conf_thresh: float,
    iou_thresh: float,
    check_surface_contam: bool,
    contam_sensitivity: float,
    show_stain_heatmap: bool,
) -> Tuple[List[Detection], Dict[str, Image.Image]]:
    all_detections: List[Detection] = []
    annotated_images: Dict[str, Image.Image] = {}

    for img_name, pil_img in images:
        rgb_img = pil_img.convert("RGB")
        np_rgb = np.array(rgb_img)

        results = model.predict(
            source=np_rgb[:, :, ::-1],
            conf=conf_thresh,
            iou=iou_thresh,
            verbose=False,
        )

        img_detections: List[Detection] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            names = results[0].names

            for box in boxes:
                cls_id = int(box.cls[0].item())
                raw_label = str(names.get(cls_id, cls_id))
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]

                category, inherent_contam, inherent_reason = map_label_to_category(raw_label)
                is_hazard = raw_label.strip().lower() in {
                    "battery", "batteries", "e-waste", "ewaste", "electronics", "syringe"
                }

                is_contam = inherent_contam
                surface_soiled = False
                c_score = 1.0 if inherent_contam else 0.0
                c_reason = inherent_reason

                if check_surface_contam and not inherent_contam and category != "Contaminated/Trash":
                    soiled, s_score, s_reason = assess_surface_contamination(
                        np_rgb,
                        (x1, y1, x2, y2),
                        category,
                        sensitivity=contam_sensitivity,
                    )
                    c_score = s_score
                    if soiled:
                        is_contam = True
                        surface_soiled = True
                        c_reason = s_reason

                det = Detection(
                    image_name=img_name,
                    bbox=(x1, y1, x2, y2),
                    raw_label=raw_label,
                    category=category,
                    confidence=conf,
                    is_contaminated=is_contam,
                    is_hazardous=is_hazard,
                    contamination_score=c_score,
                    contamination_reason=c_reason,
                    surface_soiled=surface_soiled,
                )
                img_detections.append(det)
                all_detections.append(det)

        annotated_images[img_name] = draw_annotated_image(
            rgb_img, img_detections, show_stain_heatmap=show_stain_heatmap
        )

    return all_detections, annotated_images


def render_kpi_card(label: str, value: str, sub: str, grade: Optional[str] = None) -> None:
    grade_html = ""
    if grade:
        css_key = grade if grade in {"A", "B", "C", "D", "F"} else "NA"
        grade_html = f'<span class="tc-grade grade-{css_key}">Grade {grade}</span>'
    st.markdown(
        f"""
        <div class="tc-card">
            <div class="tc-card-label">{label}</div>
            <div class="tc-card-value">{value}{grade_html}</div>
            <div class="tc-card-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_report_json(analysis: BatchAnalysis, detections: List[Detection], model_name: str) -> str:
    payload = {
        "project": "TerraCycle AI",
        "problem_statement": PROBLEM_STATEMENT,
        "model": model_name,
        "summary": {
            "total_items": analysis.total_items,
            "quality_score": analysis.quality_score,
            "quality_grade": analysis.quality_grade,
            "quality_label": analysis.quality_label,
            "bale_verdict": analysis.bale_verdict,
            "bale_verdict_detail": analysis.bale_verdict_detail,
            "segregation_status": analysis.segregation_status,
            "segregation_issues": analysis.segregation_issues,
            "recyclable_purity_pct": analysis.recyclable_purity_pct,
            "single_stream_purity_pct": analysis.single_stream_purity_pct,
            "material_recovery_efficiency_pct": analysis.material_recovery_efficiency_pct,
            "contamination_pct": analysis.contamination_pct,
            "dominant_stream": analysis.dominant_stream,
            "is_mixed_batch": analysis.is_mixed_batch,
            "mix_severity": analysis.mix_severity,
            "after_sorting_score": analysis.after_score,
            "score_improvement": analysis.score_improvement,
            "after_sorting_purity_pct": analysis.after_purity,
            "purity_improvement_pct": analysis.purity_improvement,
            "after_sorting_mre_pct": analysis.after_mre,
            "mre_improvement_pct": analysis.mre_improvement,
            "decision_summary": analysis.decision_summary,
        },
        "sustainability_estimates": {
            "before": {
                "recoverable_mass_kg": analysis.impact_before.recoverable_mass_kg,
                "landfill_diversion_pct": analysis.impact_before.landfill_diversion_pct,
                "est_co2e_saved_kg": analysis.impact_before.est_co2e_saved_kg,
            },
            "after": {
                "recoverable_mass_kg": analysis.impact_after.recoverable_mass_kg,
                "landfill_diversion_pct": analysis.impact_after.landfill_diversion_pct,
                "est_co2e_saved_kg": analysis.impact_after.est_co2e_saved_kg,
            },
        },
        "category_counts": analysis.category_counts,
        "category_percentages": analysis.category_percentages,
        "recommendations": [
            {
                "id": r.intervention_id,
                "priority": r.priority,
                "action_type": r.action_type,
                "title": r.title,
                "detail": r.detail,
                "effort_level": r.effort_level,
                "destination_bin": r.destination_bin,
                "affected_count": r.affected_count,
                "estimated_purity_gain": r.estimated_purity_gain,
                "estimated_mre_gain": r.estimated_mre_gain,
            }
            for r in analysis.recommendations
        ],
        "detections": [
            {
                "image": d.image_name,
                "category": d.category,
                "raw_label": d.raw_label,
                "confidence": round(d.confidence, 4),
                "is_contaminated": d.is_contaminated,
                "is_hazardous": d.is_hazardous,
                "surface_soiled": d.surface_soiled,
                "contamination_score": d.contamination_score,
                "reason": d.contamination_reason,
                "bbox": list(d.bbox),
            }
            for d in detections
        ],
    }
    return json.dumps(payload, indent=2)


def build_executive_markdown(analysis: BatchAnalysis, model_name: str, num_images: int) -> str:
    rec_lines = "\n".join(
        f"- **[{r.priority}] {r.title}** *(Effort: {r.effort_level} → {r.destination_bin})* — "
        f"{r.detail} (Est. Quality Gain: `+{r.estimated_purity_gain:.1f}%`, MRE Gain: `+{r.estimated_mre_gain:.1f}%`)"
        for r in analysis.recommendations
    )
    seg_lines = (
        "\n".join(f"- {issue}" for issue in analysis.segregation_issues)
        if analysis.segregation_issues
        else "- No improper segregation detected."
    )
    return f"""# TerraCycle AI — Batch Recycling Quality Report

**Model:** `{model_name}` | **Images Analyzed:** {num_images} | **Items Detected:** {analysis.total_items}

## Executive Decision
- **Bale Acceptance Verdict:** `{analysis.bale_verdict}` — {analysis.bale_verdict_detail}
- **Overall Batch Quality Score:** **{analysis.quality_score:.1f}% (Grade {analysis.quality_grade})**
- **Recyclable Purity:** {analysis.recyclable_purity_pct:.1f}%
- **Single-Stream Purity:** {analysis.single_stream_purity_pct:.1f}% (Dominant: {analysis.dominant_stream or 'None'}, {analysis.mix_severity})
- **Material Recovery Efficiency (MRE):** {analysis.material_recovery_efficiency_pct:.1f}%
- **Contamination Rate:** {analysis.contamination_pct:.1f}%
- **Segregation Status:** {analysis.segregation_status}

## Segregation Findings
{seg_lines}

## Targeted Sorting Interventions
{rec_lines}

## Before vs. After Sorting Simulation
| Metric | Before Sorting | After Sorting | Improvement |
| --- | ---: | ---: | ---: |
| Quality Score (%) | {analysis.before_score:.1f}% | {analysis.after_score:.1f}% | {analysis.score_improvement:+.1f}% |
| Single-Stream Purity (%) | {analysis.before_purity:.1f}% | {analysis.after_purity:.1f}% | {analysis.purity_improvement:+.1f}% |
| Material Recovery Efficiency (%) | {analysis.before_mre:.1f}% | {analysis.after_mre:.1f}% | {analysis.mre_improvement:+.1f}% |

## Illustrative Sustainability Impact
- **Recoverable Mass:** {analysis.impact_before.recoverable_mass_kg:.2f} kg → **{analysis.impact_after.recoverable_mass_kg:.2f} kg**
- **Landfill Diversion Rate:** {analysis.impact_before.landfill_diversion_pct:.1f}% → **{analysis.impact_after.landfill_diversion_pct:.1f}%**
- **Est. CO₂e Avoided:** {analysis.impact_before.est_co2e_saved_kg:.2f} kg → **{analysis.impact_after.est_co2e_saved_kg:.2f} kg**

---
*Note: Sustainability figures are illustrative per-batch estimates using average item weights and recycling emission factors.*
"""


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ TerraCycle AI Controls")

    available_weights = discover_weights()
    uploaded_pt = st.file_uploader(
        "Optional: Upload custom `.pt` weights",
        type=["pt"],
        help="Drop in a custom trained WaRP-D `best.pt` or any YOLOv8 waste model.",
    )

    active_weights_path: Optional[str] = None
    active_model_label = ""

    if uploaded_pt is not None:
        tmp_pt = Path(tempfile.gettempdir()) / f"terracycle_{uploaded_pt.name}"
        tmp_pt.write_bytes(uploaded_pt.getvalue())
        active_weights_path = str(tmp_pt)
        active_model_label = f"{uploaded_pt.name} (uploaded)"
    elif available_weights:
        weight_labels = [str(p.relative_to(BASE_DIR)) for p in available_weights]
        default_idx = 0
        for i, lbl in enumerate(weight_labels):
            if "waste" in lbl.lower() or "best" in lbl.lower():
                default_idx = i
                break
        selected_label = st.selectbox("YOLOv8 Model Weights", weight_labels, index=default_idx)
        active_weights_path = str(BASE_DIR / selected_label)
        active_model_label = selected_label
    else:
        st.warning("No local `.pt` weights found in `models/`. Falling back to `yolov8n.pt`.")
        active_weights_path = "yolov8n.pt"
        active_model_label = "yolov8n.pt (COCO fallback)"

    st.divider()
    st.markdown("### 🎛️ Detection Parameters")
    conf_thresh = st.slider("Confidence Threshold", 0.15, 0.90, 0.30, 0.05)
    iou_thresh = st.slider("IoU (NMS) Threshold", 0.20, 0.85, 0.45, 0.05)

    st.divider()
    st.markdown("### 🧪 Contamination & Segregation")
    check_surface_contam = st.toggle(
        "Surface contamination check (OpenCV)",
        value=True,
        help="Inspects HSV/LAB stain patterns inside recyclable boxes to detect visible food/liquid residue.",
    )
    show_stain_heatmap = st.toggle(
        "Highlight stain overlay heatmap",
        value=True,
        disabled=not check_surface_contam,
        help="Overlays detected stain/residue patches inside flagged bounding boxes.",
    )
    contam_sensitivity = st.slider(
        "Contamination Sensitivity",
        0.10,
        0.90,
        0.45,
        0.05,
        disabled=not check_surface_contam,
        help="Lower = fewer alerts (conservative). Higher = flags subtle stains more aggressively.",
    )
    soiled_policy = st.radio(
        "Simulation Policy: Soiled Items",
        ["Remove / Divert soiled items", "Rinse & Recover soiled items"],
        index=0,
    )
    treat_soiled_as_discard = soiled_policy.startswith("Remove")

    st.divider()
    show_side_by_side = st.toggle("Show Original vs. Annotated", value=True)


# ---------------------------------------------------------------------------
# Hero Header & Problem Statement Context
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="tc-hero">
        <h1>♻️ TerraCycle AI — Intelligent Waste Quality &amp; Recycling Assistant</h1>
        <p>Beyond basic classification: visible contamination detection • batch-level quality &amp; MRE grading • segregation diagnostics • interactive sorting purity simulation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("📌 Project Problem Statement & System Scope"):
    st.write(PROBLEM_STATEMENT)

# Load model
model: Optional[YOLO] = None
if active_weights_path:
    try:
        model = load_yolo_model(active_weights_path)
        model_classes = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        with st.sidebar:
            with st.expander(f"Model Info ({len(model_classes)} classes)"):
                st.caption(f"**Active:** `{active_model_label}`")
                st.write(", ".join(f"`{c}`" for c in model_classes))
    except Exception as exc:
        st.error(f"Failed to load model `{active_model_label}`: {exc}")
        st.stop()


# ---------------------------------------------------------------------------
# Image Upload / Sample Loader
# ---------------------------------------------------------------------------

sample_files = discover_samples()

col_up, col_sample = st.columns([2.2, 1.0])
with col_up:
    uploaded_files = st.file_uploader(
        "Upload single or multiple waste batch images (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

with col_sample:
    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
    use_samples = False
    if sample_files:
        use_samples = st.checkbox(
            f"Use sample batch ({len(sample_files)} images in `sample_inputs/`)",
            value=(not uploaded_files),
        )
    else:
        st.info("No images in `sample_inputs/`. Upload images on the left to begin.")

images_to_process: List[Tuple[str, Image.Image]] = []
if uploaded_files:
    for uf in uploaded_files:
        img = ImageOps.exif_transpose(Image.open(uf)).convert("RGB")
        images_to_process.append((uf.name, img))
elif use_samples and sample_files:
    for sp in sample_files:
        img = ImageOps.exif_transpose(Image.open(sp)).convert("RGB")
        images_to_process.append((sp.name, img))

if not images_to_process:
    st.info("Upload one or more waste batch images above to run YOLOv8n detection and generate your recycling quality report.")
    st.stop()


# ---------------------------------------------------------------------------
# Run Inference & Analysis
# ---------------------------------------------------------------------------

with st.spinner(f"Analyzing {len(images_to_process)} image(s) with YOLOv8n + Contamination Diagnostics..."):
    detections, annotated_map = run_inference_on_batch(
        model=model,
        images=images_to_process,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        check_surface_contam=check_surface_contam,
        contam_sensitivity=contam_sensitivity,
        show_stain_heatmap=show_stain_heatmap,
    )
    analysis = analyze_batch(
        detections=detections,
        treat_soiled_as_discard=treat_soiled_as_discard,
    )

# ---------------------------------------------------------------------------
# Hero KPI Strip (includes MRE & Bale Verdict!)
# ---------------------------------------------------------------------------

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    render_kpi_card(
        "Quality Score",
        f"{analysis.quality_score:.1f}%",
        analysis.quality_label,
        grade=analysis.quality_grade,
    )
with k2:
    render_kpi_card(
        "Recovery Efficiency",
        f"{analysis.material_recovery_efficiency_pct:.1f}%",
        f"After sort: {analysis.after_mre:.1f}% ({analysis.mre_improvement:+.1f}%)",
    )
with k3:
    render_kpi_card(
        "Recyclable Purity",
        f"{analysis.recyclable_purity_pct:.1f}%",
        f"{analysis.clean_recyclable_count}/{analysis.total_items} clean items",
    )
with k4:
    dom_text = analysis.dominant_stream or "None"
    render_kpi_card(
        "Single-Stream Purity",
        f"{analysis.single_stream_purity_pct:.1f}%",
        f"Dom: {dom_text} • {analysis.mix_severity}",
    )
with k5:
    flagged_total = analysis.non_recyclable_count + analysis.surface_soiled_count
    render_kpi_card(
        "Contamination",
        f"{analysis.contamination_pct:.1f}%",
        f"{flagged_total} flagged item(s)",
    )
with k6:
    render_kpi_card(
        "Bale Verdict",
        analysis.bale_verdict,
        analysis.segregation_status,
    )

# Executive Decision Banner
verdict_cls = f"verdict-{analysis.bale_verdict}" if analysis.bale_verdict in {"ACCEPTED", "CONDITIONAL", "REJECTED"} else "verdict-NA"
st.markdown(
    f'<div class="tc-decision {verdict_cls}">'
    f'<strong>🧭 Decision Brief ({analysis.bale_verdict}):</strong> '
    f'{analysis.decision_summary.replace("**", "")}'
    f'</div>',
    unsafe_allow_html=True,
)

# Segregation Issues Panel (compact)
if analysis.segregation_issues:
    with st.expander(f"⚠️ Improper Segregation & Contamination Findings ({len(analysis.segregation_issues)} issue(s))", expanded=True):
        for issue in analysis.segregation_issues:
            st.markdown(f"- {issue}")


# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_compare, tab_composition, tab_sorting, tab_log, tab_align = st.tabs(
    [
        "🖼️ Detection & Contamination",
        "⚖️ Conventional vs. TerraCycle AI",
        "📊 Material Breakdown",
        "🧭 Interventions & What-If Simulator",
        "📋 Log & Executive Reports",
        "🎯 Problem Statement Mapping",
    ]
)

# --- Tab 1: Detection & Contamination Gallery ---
with tab_overview:
    st.subheader("YOLOv8n Detection & Visible Contamination Inspection")
    legend_html = "  •  ".join(
        f"<span style='color:{CATEGORY_COLORS_HEX[c]};font-weight:700;'>■ {c}</span>"
        for c in CORE_CATEGORIES
    )
    if show_stain_heatmap and check_surface_contam:
        legend_html += "  •  <span style='color:#ef4444;font-weight:700;'>▓ Red Tint = Detected Surface Stain Patch</span>"
    st.caption(f"Legend: {legend_html}", unsafe_allow_html=True)

    for img_name, orig_img in images_to_process:
        img_dets = [d for d in detections if d.image_name == img_name]
        soiled_n = sum(1 for d in img_dets if d.surface_soiled or d.is_hazardous)
        trash_n = sum(1 for d in img_dets if d.category == "Contaminated/Trash")

        with st.container(border=True):
            header_l, header_r = st.columns([3, 2])
            with header_l:
                st.markdown(f"**📄 `{img_name}`**")
            with header_r:
                st.markdown(
                    f"<div style='text-align:right;font-size:0.86rem;color:#475569;'>"
                    f"<b>{len(img_dets)}</b> item(s) • "
                    f"<b>{trash_n}</b> trash/non-recyc • "
                    f"<b>{soiled_n}</b> soiled/hazard"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            if show_side_by_side:
                c_orig, c_ann = st.columns(2)
                with c_orig:
                    st.image(orig_img, caption="Original Input", use_container_width=True)
                with c_ann:
                    cap = "YOLOv8n + Contamination Overlay" if (show_stain_heatmap and check_surface_contam) else "YOLOv8n Annotated"
                    st.image(annotated_map[img_name], caption=cap, use_container_width=True)
            else:
                st.image(annotated_map[img_name], caption="YOLOv8n Annotated", use_container_width=True)

            if img_dets:
                summary_chips = [
                    f"{cat}: {sum(1 for d in img_dets if d.category == cat)}"
                    for cat in CORE_CATEGORIES
                    if any(d.category == cat for d in img_dets)
                ]
                st.caption("Material summary: " + " | ".join(summary_chips))


# --- Tab 2: Conventional Classifier vs. TerraCycle AI ---
with tab_compare:
    st.subheader("Why Batch-Level Quality Intelligence Matters")
    st.caption("Direct comparison on the exact batch you just uploaded:")

    raw_basic_summary = ", ".join(
        f"{cnt} {cat}"
        for cat, cnt in analysis.category_counts.items()
        if cnt > 0
    ) or "No detections"

    col_conv, col_tc = st.columns(2)
    with col_conv:
        st.markdown(
            f"""
            <div class="tc-compare">
                <h4 style="margin-top:0;color:#334155;">Conventional Waste Classifier</h4>
                <p><strong>Output:</strong> Only basic material counts:</p>
                <p style="font-family:monospace;background:#e2e8f0;padding:0.5rem 0.7rem;border-radius:6px;">
                    {raw_basic_summary}
                </p>
                <ul style="font-size:0.9rem;color:#475569;margin-top:0.8rem;">
                    <li>No visible surface-contamination flagging</li>
                    <li>No dry-fiber vs. container segregation checks</li>
                    <li>No batch-level quality score or bale acceptance verdict</li>
                    <li>No Material Recovery Efficiency (MRE) estimation</li>
                    <li>No actionable sorting steps or destination bins</li>
                    <li>No post-sorting purity improvement simulation</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_tc:
        seg_bullet = (
            f"{analysis.segregation_status} ({len(analysis.segregation_issues)} issue(s))"
            if analysis.segregation_issues
            else analysis.segregation_status
        )
        st.markdown(
            f"""
            <div class="tc-compare tc-compare-ai">
                <h4 style="margin-top:0;color:#065f46;">♻️ TerraCycle AI Assistant</h4>
                <p><strong>Decision-Ready Intelligence on This Batch:</strong></p>
                <ul style="font-size:0.9rem;color:#064e3b;margin-top:0.5rem;">
                    <li><strong>Surface Contamination:</strong> {analysis.surface_soiled_count} soiled + {analysis.non_recyclable_count} trash flagged ({analysis.contamination_pct:.1f}%)</li>
                    <li><strong>Segregation Status:</strong> {seg_bullet}</li>
                    <li><strong>Batch Quality &amp; Verdict:</strong> {analysis.quality_score:.1f}% (Grade {analysis.quality_grade}) — <strong>{analysis.bale_verdict}</strong></li>
                    <li><strong>Material Recovery Efficiency:</strong> {analysis.material_recovery_efficiency_pct:.1f}% → <strong>{analysis.after_mre:.1f}%</strong> ({analysis.mre_improvement:+.1f}%)</li>
                    <li><strong>Targeted Interventions:</strong> {len(analysis.recommendations)} prioritized step(s) with effort &amp; bin routing</li>
                    <li><strong>Simulated Purity Lift:</strong> {analysis.before_purity:.1f}% → <strong>{analysis.after_purity:.1f}%</strong> ({analysis.purity_improvement:+.1f}%)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- Tab 3: Material Breakdown ---
with tab_composition:
    st.subheader("Material Composition Breakdown")

    if analysis.total_items == 0:
        st.info("No detected items to summarize yet.")
    else:
        comp_rows = []
        stacked_rows = []
        for cat in CORE_CATEGORIES:
            cnt = analysis.category_counts[cat]
            clean_c = analysis.clean_category_counts[cat]
            contam_c = analysis.contaminated_category_counts[cat]
            pct = analysis.category_percentages[cat]
            comp_rows.append(
                {
                    "Category": cat,
                    "Total Items": cnt,
                    "Clean": clean_c,
                    "Contaminated/Flagged": contam_c,
                    "Share (%)": pct,
                }
            )
            if clean_c > 0:
                stacked_rows.append({"Category": cat, "Status": "Clean", "Count": clean_c})
            if contam_c > 0:
                stacked_rows.append({"Category": cat, "Status": "Contaminated / Flagged", "Count": contam_c})

        comp_df = pd.DataFrame(comp_rows)
        stacked_df = pd.DataFrame(stacked_rows)

        c_left, c_right = st.columns([1.35, 1.0])
        with c_left:
            st.markdown("#### Clean vs. Contaminated Items by Material")
            bar_chart = (
                alt.Chart(stacked_df)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("Category:N", sort=CORE_CATEGORIES, title=None),
                    x=alt.X("Count:Q", title="Detected Items", axis=alt.Axis(tickMinStep=1)),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["Clean", "Contaminated / Flagged"],
                            range=["#10b981", "#ef4444"],
                        ),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=["Category", "Status", "Count"],
                )
                .properties(height=280)
            )
            st.altair_chart(bar_chart, use_container_width=True)

        with c_right:
            st.markdown("#### Batch Share (%)")
            donut_df = comp_df[comp_df["Total Items"] > 0].copy()
            donut_chart = (
                alt.Chart(donut_df)
                .mark_arc(innerRadius=58, outerRadius=108, padAngle=0.02)
                .encode(
                    theta=alt.Theta("Total Items:Q"),
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(
                            domain=CORE_CATEGORIES,
                            range=[CATEGORY_COLORS_HEX[c] for c in CORE_CATEGORIES],
                        ),
                        legend=alt.Legend(orient="bottom", columns=2),
                    ),
                    tooltip=["Category", "Total Items", alt.Tooltip("Share (%):Q", format=".1f")],
                )
                .properties(height=280)
            )
            st.altair_chart(donut_chart, use_container_width=True)

        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Share (%)": st.column_config.ProgressColumn(
                    "Share (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                )
            },
        )

        with st.expander("Raw YOLOv8 Class Counts"):
            raw_df = (
                pd.DataFrame(
                    [{"Raw Model Label": k, "Count": v} for k, v in analysis.raw_label_counts.items()]
                )
                .sort_values("Count", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(raw_df, use_container_width=True, hide_index=True)


# --- Tab 4: Targeted Sorting Interventions & Interactive What-If Simulator ---
with tab_sorting:
    col_recs, col_sim = st.columns([1.08, 1.22])

    with col_recs:
        st.subheader("Targeted Sorting Interventions")
        st.caption("Toggle interventions below to run a live **What-If** simulation on purity & recovery:")

        selected_ids: Set[str] = set()
        for rec in analysis.recommendations:
            is_actionable = rec.action_type != "keep"
            p_lower = rec.priority.lower()
            gain_txt = (
                f"Quality: <b>+{rec.estimated_purity_gain:.1f}%</b>"
                if rec.estimated_purity_gain > 0 else "Quality: optimal"
            )
            mre_txt = (
                f" • MRE: <b>+{rec.estimated_mre_gain:.1f}%</b>"
                if rec.estimated_mre_gain > 0 else ""
            )

            if is_actionable:
                checked = st.checkbox(
                    f"Apply: {rec.title}",
                    value=True,
                    key=f"sim_chk_{rec.intervention_id}",
                )
                if checked:
                    selected_ids.add(rec.intervention_id)

            st.markdown(
                f"""
                <div class="tc-rec tc-rec-{p_lower}">
                    <div class="tc-rec-title">
                        <span class="tc-badge badge-{p_lower}">{rec.priority}</span>
                        {rec.title}
                    </div>
                    <div class="tc-rec-detail">{rec.detail}</div>
                    <div class="tc-rec-meta">
                        Effort: <b>{rec.effort_level}</b> • Bin: <b>{rec.destination_bin}</b> • {gain_txt}{mre_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_sim:
        st.subheader("Live What-If Post-Sorting Simulation")
        what_if = simulate_selected_interventions(
            analysis=analysis,
            selected_ids=selected_ids,
            treat_soiled_as_discard=treat_soiled_as_discard,
        )

        w1, w2, w3, w4 = st.columns(4)
        with w1:
            st.metric(
                "Simulated Quality",
                f"{what_if['quality_score']:.1f}%",
                delta=f"{what_if['delta_score']:+.1f}%",
            )
        with w2:
            st.metric(
                "Single-Stream Purity",
                f"{what_if['single_stream_purity']:.1f}%",
                delta=f"{what_if['delta_purity']:+.1f}%",
            )
        with w3:
            st.metric(
                "Recovery Eff. (MRE)",
                f"{what_if['mre_pct']:.1f}%",
                delta=f"{what_if['delta_mre']:+.1f}%",
            )
        with w4:
            st.metric("Post-Sort Verdict", str(what_if["bale_verdict"]))

        if len(analysis.simulation_stages) >= 2:
            stage_order = [s.stage for s in analysis.simulation_stages]
            sim_rows = []
            for s in analysis.simulation_stages:
                sim_rows.append({"Stage": s.stage, "Metric": "Quality Score (%)", "Value": s.quality_score})
                sim_rows.append({"Stage": s.stage, "Metric": "Single-Stream Purity (%)", "Value": s.single_stream_purity})
                sim_rows.append({"Stage": s.stage, "Metric": "Recovery Efficiency (%)", "Value": s.material_recovery_efficiency})
                sim_rows.append({"Stage": s.stage, "Metric": "Contamination Rate (%)", "Value": s.contamination_rate})

            sim_df = pd.DataFrame(sim_rows)
            sim_chart = (
                alt.Chart(sim_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Stage:N", sort=stage_order, title=None, axis=alt.Axis(labelAngle=-12)),
                    xOffset="Metric:N",
                    y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 100]), title="Percentage (%)"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=[
                                "Quality Score (%)",
                                "Single-Stream Purity (%)",
                                "Recovery Efficiency (%)",
                                "Contamination Rate (%)",
                            ],
                            range=["#059669", "#2563eb", "#0d9488", "#ef4444"],
                        ),
                        legend=alt.Legend(orient="top", columns=2),
                    ),
                    tooltip=["Stage", "Metric", alt.Tooltip("Value:Q", format=".1f")],
                )
                .properties(height=300)
            )
            st.altair_chart(sim_chart, use_container_width=True)

        st.markdown("#### 🌱 Illustrative Sustainability Impact (Full Sorting)")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric(
                "Recoverable Mass (kg)",
                f"{analysis.impact_after.recoverable_mass_kg:.2f} kg",
                delta=f"{analysis.impact_after.recoverable_mass_kg - analysis.impact_before.recoverable_mass_kg:+.2f} kg",
            )
        with s2:
            st.metric(
                "Landfill Diversion (%)",
                f"{analysis.impact_after.landfill_diversion_pct:.1f}%",
                delta=f"{analysis.impact_after.landfill_diversion_pct - analysis.impact_before.landfill_diversion_pct:+.1f}%",
            )
        with s3:
            st.metric(
                "Est. CO₂e Avoided (kg)",
                f"{analysis.impact_after.est_co2e_saved_kg:.2f} kg",
                delta=f"{analysis.impact_after.est_co2e_saved_kg - analysis.impact_before.est_co2e_saved_kg:+.2f} kg",
            )
        st.caption(
            "Sustainability figures are illustrative decision-support estimates using average per-item "
            "weights (e.g., PET bottle ~35 g, glass bottle ~260 g, cardboard box ~280 g) and typical "
            "recycling emission-reduction factors."
        )


# --- Tab 5: Detection Log & Executive Reports ---
with tab_log:
    st.subheader("Per-Item Detection Log & Report Exports")

    if not detections:
        st.info("No detections recorded for the current batch.")
    else:
        log_df = pd.DataFrame(
            [
                {
                    "Image": d.image_name,
                    "Category": d.category,
                    "Raw Label": d.raw_label,
                    "Confidence (%)": round(d.confidence * 100, 1),
                    "Status": (
                        "Hazardous" if d.is_hazardous
                        else "Soiled/Contaminated" if d.surface_soiled
                        else "Non-Recyclable" if d.category == "Contaminated/Trash"
                        else "Clean"
                    ),
                    "Stain Index": d.contamination_score,
                    "Notes": d.contamination_reason or "Clean recyclable",
                    "BBox (x1,y1,x2,y2)": str(d.bbox),
                }
                for d in detections
            ]
        )

        f1, f2 = st.columns(2)
        with f1:
            cat_filter = st.multiselect(
                "Filter by Category",
                options=sorted(log_df["Category"].unique()),
                default=sorted(log_df["Category"].unique()),
            )
        with f2:
            status_filter = st.multiselect(
                "Filter by Status",
                options=sorted(log_df["Status"].unique()),
                default=sorted(log_df["Status"].unique()),
            )

        filtered_df = log_df[
            log_df["Category"].isin(cat_filter) & log_df["Status"].isin(status_filter)
        ]
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "⬇️ Detection Log (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="terracycle_detections.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "⬇️ Quality Report (JSON)",
                data=build_report_json(analysis, detections, active_model_label).encode("utf-8"),
                file_name="terracycle_batch_report.json",
                mime="application/json",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "⬇️ Executive Summary (MD)",
                data=build_executive_markdown(analysis, active_model_label, len(images_to_process)).encode("utf-8"),
                file_name="terracycle_executive_summary.md",
                mime="text/markdown",
                use_container_width=True,
            )


# --- Tab 6: Problem Statement Mapping & Model Reference ---
with tab_align:
    st.subheader("Problem Statement → Implemented System Alignment")
    st.info(PROBLEM_STATEMENT)

    mapping_df = pd.DataFrame(
        [
            {
                "Problem Statement Objective": "Classify basic waste materials",
                "TerraCycle AI Implementation": "YOLOv8n object detector mapping 12-class waste weights (plus 28-class WaRP-D support) into 6 core streams.",
                "Where in App": "Tab 1 & Tab 3",
            },
            {
                "Problem Statement Objective": "Detect visible surface contamination",
                "TerraCycle AI Implementation": "Material-calibrated OpenCV HSV/LAB stain & blotchiness detector + visual red stain-patch heatmap overlay.",
                "Where in App": "Sidebar + Tab 1",
            },
            {
                "Problem Statement Objective": "Flag mixed materials & improper segregation",
                "TerraCycle AI Implementation": "Detects multi-stream mixing, Shannon diversity, dry-fiber vs. container conflicts, trash & hazardous co-mingling.",
                "Where in App": "Header Banner + Tab 2",
            },
            {
                "Problem Statement Objective": "Evaluate batch quality & recovery efficiency",
                "TerraCycle AI Implementation": "Computes Quality Score (0–100%, Grade A–F), Bale Verdict (ACCEPTED/CONDITIONAL/REJECTED), and Material Recovery Efficiency (MRE %).",
                "Where in App": "KPI Strip + Tab 2",
            },
            {
                "Problem Statement Objective": "Recommend targeted sorting interventions",
                "TerraCycle AI Implementation": "Generates prioritized HIGH/MEDIUM/LOW sorting actions with effort tier, destination bin, and estimated Quality & MRE gain.",
                "Where in App": "Tab 4",
            },
            {
                "Problem Statement Objective": "Simulate post-sorting purity & sustainability",
                "TerraCycle AI Implementation": "Interactive What-If checkboxes + staged Before vs. After chart + illustrative landfill diversion & CO₂e avoided estimates.",
                "Where in App": "Tab 4 + Tab 5 Exports",
            },
        ]
    )
    st.dataframe(mapping_df, use_container_width=True, hide_index=True)

    st.markdown("#### Scoring & Recovery Efficiency Formulas")
    st.latex(
        r"\text{Quality Score} = \text{clip}\!\left(0.60 \times \text{Recyclable Purity} + 0.40 \times \text{Single-Stream Purity} - P_{\text{hazard}},\; 0,\; 100\right)"
    )
    st.latex(
        r"\text{MRE (\%)} = \text{clip}\!\left(\text{Recyclable Purity} - D_{\text{contam}} - D_{\text{mix}} - D_{\text{fiber/container}} - D_{\text{hazard}},\; 0,\; 100\right)"
    )

    if (RESULTS_DIR / "results.png").exists():
        st.markdown("#### Reference Training Plots from Base Repository (`Results/`)")
        r1, r2 = st.columns(2)
        with r1:
            st.image(str(RESULTS_DIR / "results.png"), caption="Base Repo Training Curves (WaRP-D)", use_container_width=True)
        with r2:
            if (RESULTS_DIR / "confusion_matrix.png").exists():
                st.image(str(RESULTS_DIR / "confusion_matrix.png"), caption="Base Repo Confusion Matrix", use_container_width=True)
