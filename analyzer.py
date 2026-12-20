"""
TerraCycle AI — Core Waste Quality & Recycling Analysis Engine.

Aligned directly with the project Problem Statement:
1. Classifies multi-material waste categories across supported YOLOv8 schemas.
2. Detects visible surface contamination & unemptied/hazardous items (with optional stain heatmap).
3. Evaluates batch-level recycling quality, improper segregation risk, bale acceptance verdict,
   and Material Recovery Efficiency (MRE %).
4. Recommends prioritized, targeted sorting interventions with effort & destination bin guidance.
5. Simulates post-sorting purity, MRE %, quality score, and sustainability impact — both full
   step-by-step trajectory and interactive "What-If" intervention selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Project Problem Statement
# ---------------------------------------------------------------------------

PROBLEM_STATEMENT = (
    "Conventional waste classification systems primarily identify basic material "
    "categories such as plastic, paper, metal, and glass, but often lack comprehensive "
    "batch-level recycling quality assessment and actionable sorting guidance. Surface "
    "contamination, mixed materials, and improper waste segregation can reduce recyclable "
    "material purity and material recovery efficiency. TerraCycle AI proposes a computer "
    "vision-based intelligent recycling assistant that classifies waste materials, detects "
    "visible contamination, evaluates overall batch quality, and recommends targeted sorting "
    "interventions. Additionally, the system simulates potential improvements in recyclable "
    "purity following sorting, supporting data-driven recycling decisions and sustainable "
    "waste management."
)

# ---------------------------------------------------------------------------
# Core TerraCycle AI Categories & Styling
# ---------------------------------------------------------------------------

CORE_CATEGORIES: List[str] = [
    "Plastic",
    "Paper",
    "Cardboard",
    "Metal",
    "Glass",
    "Contaminated/Trash",
]

RECYCLABLE_CATEGORIES = {"Plastic", "Paper", "Cardboard", "Metal", "Glass"}

# Material stream groups for improper segregation detection
FIBER_STREAM = {"Paper", "Cardboard"}
CONTAINER_STREAM = {"Plastic", "Metal", "Glass"}

# Illustrative per-item weight (kg) & avoided CO2e (kg CO2e per kg recycled)
# Used for educational / decision-support sustainability estimates (EPA WARM-inspired ranges)
AVG_ITEM_WEIGHT_KG: Dict[str, float] = {
    "Plastic": 0.035,
    "Paper": 0.050,
    "Cardboard": 0.280,
    "Metal": 0.015,
    "Glass": 0.260,
    "Contaminated/Trash": 0.080,
}

CO2E_SAVED_PER_KG: Dict[str, float] = {
    "Plastic": 1.50,
    "Paper": 1.20,
    "Cardboard": 1.10,
    "Metal": 9.00,   # Recycled aluminum/steel delivers major energy savings
    "Glass": 0.30,
    "Contaminated/Trash": 0.0,
}

# RGB color palette for bounding boxes, badges, and charts
CATEGORY_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "Plastic": (37, 99, 235),            # Royal Blue
    "Paper": (217, 119, 6),              # Amber
    "Cardboard": (146, 64, 14),          # Warm Kraft Brown
    "Metal": (71, 85, 105),              # Slate Steel
    "Glass": (13, 148, 136),             # Teal Glass
    "Contaminated/Trash": (220, 38, 38), # Alert Red
}

CATEGORY_COLORS_HEX: Dict[str, str] = {
    cat: f"#{r:02x}{g:02x}{b:02x}"
    for cat, (r, g, b) in CATEGORY_COLORS_RGB.items()
}

HAZARDOUS_RAW_LABELS = {"battery", "batteries", "e-waste", "ewaste", "electronics", "syringe"}

CONTAMINATED_RAW_SUBSTRINGS = (
    "trash",
    "garbage",
    "waste",
    "general",
    "biological",
    "organic",
    "food",
    "dirty",
    "soiled",
    "contam",
    "diaper",
    "cigarette",
)

# ---------------------------------------------------------------------------
# Label Mapping Across Supported YOLOv8 Model Schemas
# ---------------------------------------------------------------------------

EXACT_LABEL_MAP: Dict[str, str] = {
    # 12-class waste model (kendrickfff/waste-classification-yolov8-ken)
    "plastic": "Plastic",
    "paper": "Paper",
    "cardboard": "Cardboard",
    "metal": "Metal",
    "brown-glass": "Glass",
    "green-glass": "Glass",
    "white-glass": "Glass",
    "glass": "Glass",
    "biological": "Contaminated/Trash",
    "trash": "Contaminated/Trash",
    "battery": "Contaminated/Trash",
    "clothes": "Contaminated/Trash",
    "shoes": "Contaminated/Trash",
    # 6-class README schema
    "organic": "Contaminated/Trash",
    "general": "Contaminated/Trash",
    "general waste": "Contaminated/Trash",
    "contaminated": "Contaminated/Trash",
    "non-recyclable": "Contaminated/Trash",
    # 28-class WaRP-D dataset (from repo notebook)
    "cans": "Metal",
    "can": "Metal",
    "juice-cardboard": "Cardboard",
    "milk-cardboard": "Cardboard",
    "detergent-box": "Cardboard",
    "detergent-color": "Plastic",
    "detergent-transparent": "Plastic",
    "detergent-white": "Plastic",
    "canister": "Plastic",
    "glass-transp": "Glass",
    "glass-dark": "Glass",
    "glass-green": "Glass",
    # Common COCO fallback classes (if user runs plain yolov8n.pt)
    "bottle": "Plastic",
    "cup": "Plastic",
    "bowl": "Plastic",
    "wine glass": "Glass",
    "vase": "Glass",
    "book": "Paper",
    "fork": "Metal",
    "knife": "Metal",
    "spoon": "Metal",
    "banana": "Contaminated/Trash",
    "apple": "Contaminated/Trash",
    "sandwich": "Contaminated/Trash",
    "orange": "Contaminated/Trash",
    "broccoli": "Contaminated/Trash",
    "carrot": "Contaminated/Trash",
    "hot dog": "Contaminated/Trash",
    "pizza": "Contaminated/Trash",
    "donut": "Contaminated/Trash",
    "cake": "Contaminated/Trash",
}


def map_label_to_category(raw_label: str) -> Tuple[str, bool, Optional[str]]:
    """
    Map a raw YOLO class label to one of the 6 core TerraCycle AI categories.

    Returns:
        (core_category, inherent_contamination, inherent_reason)
    """
    norm = raw_label.strip().lower()

    if norm in EXACT_LABEL_MAP:
        cat = EXACT_LABEL_MAP[norm]
        if norm in HAZARDOUS_RAW_LABELS:
            return cat, True, f"Hazardous item ({raw_label})"
        if norm in {"clothes", "shoes"}:
            return cat, True, f"Non-container textile ({raw_label})"
        if cat == "Contaminated/Trash":
            return cat, True, f"Non-recyclable / organic ({raw_label})"
        return cat, False, None

    if norm.startswith("glass-"):
        return "Glass", False, None
    if norm.startswith("bottle-") or norm.startswith("detergent-") or "plastic" in norm:
        if norm.endswith("-full"):
            return "Plastic", True, f"Unemptied container / liquid residue ({raw_label})"
        return "Plastic", False, None
    if "cardboard" in norm or "carton" in norm or "box" in norm:
        return "Cardboard", False, None
    if "paper" in norm or "newspaper" in norm or "magazine" in norm:
        return "Paper", False, None
    if any(k in norm for k in ("metal", "aluminum", "aluminium", "foil", "tin")):
        return "Metal", False, None
    if "glass" in norm or "jar" in norm:
        return "Glass", False, None
    if any(k in norm for k in HAZARDOUS_RAW_LABELS):
        return "Contaminated/Trash", True, f"Hazardous item ({raw_label})"
    if any(k in norm for k in CONTAMINATED_RAW_SUBSTRINGS):
        return "Contaminated/Trash", True, f"Contaminated / non-recyclable ({raw_label})"

    return "Contaminated/Trash", True, f"Unclassified material ({raw_label})"


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    image_name: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    raw_label: str
    category: str
    confidence: float
    is_contaminated: bool = False
    is_hazardous: bool = False
    contamination_score: float = 0.0
    contamination_reason: Optional[str] = None
    surface_soiled: bool = False


@dataclass
class SortingRecommendation:
    intervention_id: str
    priority: str            # "HIGH", "MEDIUM", "LOW"
    action_type: str         # "hazard", "remove_trash", "remove_soiled", "separate_stream", "keep"
    title: str
    detail: str
    affected_category: str
    affected_count: int
    estimated_purity_gain: float
    estimated_mre_gain: float = 0.0
    effort_level: str = "Quick Pick"         # "HazMat", "Quick Pick", "Manual Sort", "Wash & Re-route", "None"
    destination_bin: str = "Primary Stream"


@dataclass
class SimulationStage:
    stage: str
    quality_score: float
    single_stream_purity: float
    recyclable_purity: float
    material_recovery_efficiency: float
    contamination_rate: float
    remaining_items: int
    description: str


@dataclass
class SustainabilityImpact:
    recoverable_mass_kg: float
    diverted_waste_kg: float
    landfill_diversion_pct: float
    est_co2e_saved_kg: float


@dataclass
class BatchAnalysis:
    total_items: int
    category_counts: Dict[str, int]
    category_percentages: Dict[str, float]
    clean_category_counts: Dict[str, int]
    contaminated_category_counts: Dict[str, int]
    raw_label_counts: Dict[str, int]
    clean_recyclable_count: int
    surface_soiled_count: int
    non_recyclable_count: int
    hazardous_count: int
    dominant_stream: Optional[str]
    dominant_clean_count: int
    mixed_streams: List[str]
    is_mixed_batch: bool
    mix_severity: str                  # "Empty", "Single-Stream", "Lightly Mixed", "Heavily Mixed"
    segregation_status: str            # "N/A", "Properly Segregated", "Improperly Segregated"
    segregation_issues: List[str]
    has_contamination: bool
    recyclable_purity_pct: float       # clean_recyclables / total * 100
    single_stream_purity_pct: float    # clean_dominant / total * 100
    contamination_pct: float           # (soiled + non_recyclable) / total * 100
    material_recovery_efficiency_pct: float
    quality_score: float               # Overall 0-100% score
    quality_grade: str                 # A / B / C / D / F / N/A
    quality_label: str
    bale_verdict: str                  # "ACCEPTED", "CONDITIONAL", "REJECTED", "N/A"
    bale_verdict_detail: str
    decision_summary: str
    recommendations: List[SortingRecommendation] = field(default_factory=list)
    simulation_stages: List[SimulationStage] = field(default_factory=list)
    before_score: float = 0.0
    after_score: float = 0.0
    score_improvement: float = 0.0
    before_purity: float = 0.0
    after_purity: float = 0.0
    purity_improvement: float = 0.0
    before_mre: float = 0.0
    after_mre: float = 0.0
    mre_improvement: float = 0.0
    diverted_items: int = 0
    rerouted_items: int = 0
    recovered_dominant_items: int = 0
    diversity_index: float = 0.0
    impact_before: SustainabilityImpact = field(
        default_factory=lambda: SustainabilityImpact(0.0, 0.0, 0.0, 0.0)
    )
    impact_after: SustainabilityImpact = field(
        default_factory=lambda: SustainabilityImpact(0.0, 0.0, 0.0, 0.0)
    )


# ---------------------------------------------------------------------------
# Visual Surface Contamination Detection & Stain Mask (OpenCV)
# ---------------------------------------------------------------------------

def _compute_stain_mask(roi_rgb: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Compute HSV/LAB organic stain mask + scalar sub-scores on an RGB ROI."""
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    brown_grease = (
        ((hue >= 6) & (hue <= 36))
        & (sat >= 65)
        & (val >= 28)
        & (val <= 185)
    )
    dark_smudge = (val < 58) & (sat > 35)
    stain_ratio = float(np.mean(brown_grease))
    dark_ratio = float(np.mean(dark_smudge))

    # 4x4 patch color-irregularity score (flags blotchy discoloration vs uniform tint)
    rh, rw = lab.shape[:2]
    gh, gw = max(1, rh // 4), max(1, rw // 4)
    cells = []
    blotch_mask = np.zeros((rh, rw), dtype=bool)
    for r_i in range(4):
        for c_i in range(4):
            y0, y1_p = r_i * gh, (rh if r_i == 3 else (r_i + 1) * gh)
            x0, x1_p = c_i * gw, (rw if c_i == 3 else (c_i + 1) * gw)
            patch = lab[y0:y1_p, x0:x1_p]
            cells.append((y0, y1_p, x0, x1_p, patch.mean(axis=(0, 1))))

    colors = np.array([c[4] for c in cells])
    median_color = np.median(colors, axis=0)
    dists = np.linalg.norm(colors - median_color, axis=1)
    for (y0, y1_p, x0, x1_p, _), dist in zip(cells, dists):
        if dist > 26.0:
            blotch_mask[y0:y1_p, x0:x1_p] = True
    blotch_ratio = float(np.mean(dists > 26.0))

    combined_mask = (brown_grease | dark_smudge) & blotch_mask
    if not np.any(combined_mask):
        combined_mask = brown_grease | dark_smudge

    return combined_mask, stain_ratio, blotch_ratio, dark_ratio


def assess_surface_contamination(
    image_rgb: np.ndarray,
    bbox: Tuple[int, int, int, int],
    category: str,
    sensitivity: float = 0.45,
) -> Tuple[bool, float, Optional[str]]:
    """
    Lightweight CV heuristic to flag visible food residue, grease, dark organic
    smudges, or wet stains inside a detected recyclable bounding box.
    Calibrated per material so uniform kraft cardboard / tinted glass are not
    falsely penalized.
    """
    if category == "Contaminated/Trash":
        return True, 1.0, "Non-recyclable / contaminated class"

    h_img, w_img = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)

    if (x2 - x1) < 28 or (y2 - y1) < 28:
        return False, 0.0, None

    dx = int((x2 - x1) * 0.14)
    dy = int((y2 - y1) * 0.14)
    roi = image_rgb[y1 + dy : y2 - dy, x1 + dx : x2 - dx]
    if roi.size == 0 or roi.shape[0] < 16 or roi.shape[1] < 16:
        return False, 0.0, None

    roi_small = cv2.resize(roi, (96, 96), interpolation=cv2.INTER_AREA)
    _, stain_ratio, blotch_ratio, dark_ratio = _compute_stain_mask(roi_small)

    if category == "Cardboard":
        raw_score = 0.55 * blotch_ratio + 0.45 * min(dark_ratio * 2.5, 1.0)
        reason_hint = "Possible wet/grease staining on cardboard"
    elif category == "Glass":
        raw_score = 0.65 * blotch_ratio + 0.35 * stain_ratio
        reason_hint = "Visible residue/discoloration on glass"
    elif category == "Paper":
        raw_score = 0.45 * stain_ratio + 0.40 * blotch_ratio + 0.15 * dark_ratio
        reason_hint = "Food/liquid stain detected on paper"
    elif category == "Plastic":
        raw_score = 0.45 * stain_ratio + 0.35 * blotch_ratio + 0.20 * dark_ratio
        reason_hint = "Possible food/liquid residue on plastic"
    else:  # Metal
        raw_score = 0.40 * stain_ratio + 0.40 * blotch_ratio + 0.20 * dark_ratio
        reason_hint = "Surface residue/corrosion detected on metal"

    score = float(np.clip(raw_score, 0.0, 1.0))
    threshold = 0.64 - (sensitivity * 0.40)

    if score >= threshold:
        return True, round(score, 3), f"{reason_hint} (stain index {score:.2f})"
    return False, round(score, 3), None


# ---------------------------------------------------------------------------
# Scoring, Segregation & Material Recovery Efficiency (MRE)
# ---------------------------------------------------------------------------

def _detect_segregation_issues(
    clean_recyclable_counts: Dict[str, int],
    non_recyclable_count: int,
    surface_soiled_count: int,
    hazardous_count: int,
) -> Tuple[str, List[str]]:
    present_streams = [c for c, cnt in clean_recyclable_counts.items() if cnt > 0]
    has_fiber = any(c in FIBER_STREAM for c in present_streams)
    has_container = any(c in CONTAINER_STREAM for c in present_streams)

    issues: List[str] = []
    if hazardous_count > 0:
        issues.append(
            f"Hazardous item(s) ({hazardous_count}) mixed inside recyclable collection stream."
        )
    if non_recyclable_count > 0 and present_streams:
        issues.append(
            f"Non-recyclable / organic waste ({non_recyclable_count}) co-mingled with clean recyclables."
        )
    if surface_soiled_count > 0:
        issues.append(
            f"Surface-contaminated recyclable(s) ({surface_soiled_count}) not isolated prior to baling."
        )
    if has_fiber and has_container:
        fiber_list = [c for c in present_streams if c in FIBER_STREAM]
        cont_list = [c for c in present_streams if c in CONTAINER_STREAM]
        issues.append(
            f"Improper dry-fiber vs. container segregation: {', '.join(fiber_list)} mixed with {', '.join(cont_list)}."
        )
    elif len(present_streams) > 1:
        issues.append(
            f"Multiple recyclable materials co-mingled ({', '.join(present_streams)})."
        )

    if not issues:
        return "Properly Segregated", []
    return "Improperly Segregated", issues


def _compute_quality_metrics(
    clean_recyclables: int,
    clean_dominant: int,
    total_items: int,
    hazardous_present: bool = False,
    num_clean_streams: int = 1,
    has_fiber_container_mix: bool = False,
) -> Tuple[float, float, float, float, float]:
    """
    Returns (quality_score, single_stream_purity, recyclable_purity, contamination_rate, mre_pct).

    Quality Score (0-100%):
        Score = clip(0.60 * Recyclable_Purity + 0.40 * Single_Stream_Purity - P_hazard, 0, 100)

    Material Recovery Efficiency (MRE %, 0-100%):
        Models usable recovery yield after contamination drag, cross-stream mixing losses,
        improper dry-fiber/container segregation losses, and hazardous shutdown risk.
    """
    if total_items <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    recyclable_purity = (clean_recyclables / total_items) * 100.0
    single_stream_purity = (clean_dominant / total_items) * 100.0
    contamination_rate = ((total_items - clean_recyclables) / total_items) * 100.0
    hazard_penalty = 10.0 if hazardous_present else 0.0

    score = max(0.0, min(100.0, 0.60 * recyclable_purity + 0.40 * single_stream_purity - hazard_penalty))

    # Material Recovery Efficiency (MRE %)
    contam_drag = min(22.0, max(0.0, (contamination_rate - 5.0) * 0.45)) if clean_recyclables > 0 else 0.0
    if num_clean_streams <= 1:
        mix_drag = 0.0
    elif num_clean_streams == 2:
        mix_drag = 5.0
    else:
        mix_drag = 10.0
    fiber_mix_drag = 6.0 if has_fiber_container_mix else 0.0
    haz_mre_drag = 12.0 if hazardous_present else 0.0

    mre = max(0.0, min(100.0, recyclable_purity - contam_drag - mix_drag - fiber_mix_drag - haz_mre_drag))

    return (
        round(score, 1),
        round(single_stream_purity, 1),
        round(recyclable_purity, 1),
        round(contamination_rate, 1),
        round(mre, 1),
    )


def _grade_score(score: float, has_items: bool) -> Tuple[str, str]:
    if not has_items:
        return "N/A", "No waste items detected"
    if score >= 90:
        return "A", "High-Purity Ready for Recycling"
    if score >= 75:
        return "B", "Good — Minor Sorting Needed"
    if score >= 55:
        return "C", "Moderate — Mixed or Lightly Contaminated"
    if score >= 35:
        return "D", "Low Purity — Active Sorting Required"
    return "F", "Critical — Batch Rejection Risk"


def _compute_bale_verdict(
    total_items: int,
    contamination_pct: float,
    single_stream_purity_pct: float,
    hazardous_count: int,
) -> Tuple[str, str]:
    if total_items == 0:
        return "N/A", "Upload or load images to evaluate bale readiness."
    if hazardous_count > 0:
        return "REJECTED", "Contains hazardous/e-waste item(s) — isolate immediately before processing."
    if contamination_pct <= 5.0 and single_stream_purity_pct >= 90.0:
        return "ACCEPTED", "Meets single-stream MRF purity thresholds for direct baling."
    if contamination_pct <= 25.0 and single_stream_purity_pct >= 45.0:
        return "CONDITIONAL", "Pre-sort flagged contaminants and separate secondary streams before baling."
    return "REJECTED", "High contamination or excessive mixing — full corrective sorting required."


def _estimate_sustainability(
    clean_counts: Dict[str, int],
    total_mass_kg: float,
    mre_pct: float,
) -> SustainabilityImpact:
    if total_mass_kg <= 0:
        return SustainabilityImpact(0.0, 0.0, 0.0, 0.0)

    recoverable_mass = 0.0
    co2e_saved = 0.0
    efficiency_factor = max(0.0, min(1.0, mre_pct / 100.0))

    for cat in RECYCLABLE_CATEGORIES:
        cnt = clean_counts.get(cat, 0)
        if cnt <= 0:
            continue
        mass = cnt * AVG_ITEM_WEIGHT_KG.get(cat, 0.05) * efficiency_factor
        recoverable_mass += mass
        co2e_saved += mass * CO2E_SAVED_PER_KG.get(cat, 0.5)

    diverted_waste = max(0.0, total_mass_kg - recoverable_mass)
    diversion_pct = (recoverable_mass / total_mass_kg) * 100.0

    return SustainabilityImpact(
        recoverable_mass_kg=round(recoverable_mass, 2),
        diverted_waste_kg=round(diverted_waste, 2),
        landfill_diversion_pct=round(diversion_pct, 1),
        est_co2e_saved_kg=round(co2e_saved, 2),
    )


def _shannon_diversity(counts: List[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    nonzero = [c for c in counts if c > 0]
    if len(nonzero) <= 1:
        return 0.0
    entropy = -sum((c / total) * math.log(c / total) for c in nonzero)
    return round(entropy / math.log(len(nonzero)), 3)


def _stream_mix_flags(clean_recyclable_counts: Dict[str, int]) -> Tuple[int, bool]:
    present = [c for c, cnt in clean_recyclable_counts.items() if cnt > 0]
    has_fiber = any(c in FIBER_STREAM for c in present)
    has_cont = any(c in CONTAINER_STREAM for c in present)
    return len(present), (has_fiber and has_cont)


# ---------------------------------------------------------------------------
# Main Batch Analysis Engine
# ---------------------------------------------------------------------------

def analyze_batch(
    detections: List[Detection],
    treat_soiled_as_discard: bool = True,
) -> BatchAnalysis:
    """Compute full TerraCycle AI batch assessment, recommendations & simulation."""
    category_counts = {c: 0 for c in CORE_CATEGORIES}
    clean_counts = {c: 0 for c in CORE_CATEGORIES}
    contam_counts = {c: 0 for c in CORE_CATEGORIES}
    raw_label_counts: Dict[str, int] = {}

    surface_soiled_count = 0
    non_recyclable_count = 0
    hazardous_count = 0

    for det in detections:
        category_counts[det.category] = category_counts.get(det.category, 0) + 1
        raw_label_counts[det.raw_label] = raw_label_counts.get(det.raw_label, 0) + 1

        if det.is_hazardous:
            hazardous_count += 1

        if det.category == "Contaminated/Trash":
            non_recyclable_count += 1
            contam_counts[det.category] += 1
        elif det.is_contaminated:
            surface_soiled_count += 1
            contam_counts[det.category] += 1
        else:
            clean_counts[det.category] += 1

    total = len(detections)
    if total == 0:
        grade, label = _grade_score(0.0, False)
        verdict, v_detail = _compute_bale_verdict(0, 0.0, 0.0, 0)
        return BatchAnalysis(
            total_items=0,
            category_counts=category_counts,
            category_percentages={c: 0.0 for c in CORE_CATEGORIES},
            clean_category_counts=clean_counts,
            contaminated_category_counts=contam_counts,
            raw_label_counts={},
            clean_recyclable_count=0,
            surface_soiled_count=0,
            non_recyclable_count=0,
            hazardous_count=0,
            dominant_stream=None,
            dominant_clean_count=0,
            mixed_streams=[],
            is_mixed_batch=False,
            mix_severity="Empty",
            segregation_status="N/A",
            segregation_issues=[],
            has_contamination=False,
            recyclable_purity_pct=0.0,
            single_stream_purity_pct=0.0,
            contamination_pct=0.0,
            material_recovery_efficiency_pct=0.0,
            quality_score=0.0,
            quality_grade=grade,
            quality_label=label,
            bale_verdict=verdict,
            bale_verdict_detail=v_detail,
            decision_summary="No waste items were detected in the current batch. Lower the confidence threshold or upload clearer imagery.",
            recommendations=[
                SortingRecommendation(
                    intervention_id="none",
                    priority="LOW",
                    action_type="keep",
                    title="No waste items detected",
                    detail="Try lowering the confidence threshold in the sidebar or uploading a clearer batch image.",
                    affected_category="All",
                    affected_count=0,
                    estimated_purity_gain=0.0,
                    estimated_mre_gain=0.0,
                    effort_level="None",
                    destination_bin="—",
                )
            ],
        )

    category_percentages = {c: round((cnt / total) * 100.0, 1) for c, cnt in category_counts.items()}
    clean_recyclable_counts = {c: clean_counts[c] for c in CORE_CATEGORIES if c in RECYCLABLE_CATEGORIES}
    clean_recyclable_total = sum(clean_recyclable_counts.values())

    nonzero_clean_streams = [(c, cnt) for c, cnt in clean_recyclable_counts.items() if cnt > 0]
    if nonzero_clean_streams:
        nonzero_clean_streams.sort(key=lambda kv: (kv[1], category_counts[kv[0]]), reverse=True)
        dominant_stream, dominant_clean_count = nonzero_clean_streams[0]
        mixed_streams = [c for c, _ in nonzero_clean_streams[1:]]
    else:
        dominant_stream, dominant_clean_count = None, 0
        mixed_streams = []

    is_mixed_batch = len(mixed_streams) > 0
    if len(nonzero_clean_streams) <= 1:
        mix_severity = "Single-Stream" if dominant_stream else "No Recyclables"
    elif len(nonzero_clean_streams) == 2 and (dominant_clean_count / max(clean_recyclable_total, 1)) >= 0.70:
        mix_severity = "Lightly Mixed"
    else:
        mix_severity = "Heavily Mixed"

    seg_status, seg_issues = _detect_segregation_issues(
        clean_recyclable_counts, non_recyclable_count, surface_soiled_count, hazardous_count
    )
    has_contamination = (non_recyclable_count > 0) or (surface_soiled_count > 0) or (hazardous_count > 0)
    diversity = _shannon_diversity([cnt for _, cnt in nonzero_clean_streams])

    num_streams_before, fc_mix_before = _stream_mix_flags(clean_recyclable_counts)
    q_before, ss_before, rec_before, contam_before, mre_before = _compute_quality_metrics(
        clean_recyclables=clean_recyclable_total,
        clean_dominant=dominant_clean_count,
        total_items=total,
        hazardous_present=(hazardous_count > 0),
        num_clean_streams=num_streams_before,
        has_fiber_container_mix=fc_mix_before,
    )
    grade, label = _grade_score(q_before, True)
    verdict, v_detail = _compute_bale_verdict(total, contam_before, ss_before, hazardous_count)

    # -----------------------------------------------------------------------
    # Build Step-by-Step Sorting Interventions & Simulation Trajectory
    # -----------------------------------------------------------------------
    recommendations: List[SortingRecommendation] = []
    stages: List[SimulationStage] = [
        SimulationStage(
            stage="Before Sorting",
            quality_score=q_before,
            single_stream_purity=ss_before,
            recyclable_purity=rec_before,
            material_recovery_efficiency=mre_before,
            contamination_rate=contam_before,
            remaining_items=total,
            description="Raw incoming batch prior to targeted sorting interventions.",
        )
    ]

    cur_clean_map = dict(clean_recyclable_counts)
    cur_total = total
    cur_clean = clean_recyclable_total
    cur_dom = dominant_clean_count
    cur_haz = hazardous_count > 0
    cur_score = q_before
    cur_mre = mre_before

    # Step 1: Isolate hazardous items
    if hazardous_count > 0:
        next_total = max(0, cur_total - hazardous_count)
        ns, fcm = _stream_mix_flags(cur_clean_map)
        next_score, next_ss, next_rec, next_contam, next_mre = _compute_quality_metrics(
            cur_clean, cur_dom, next_total, False, ns, fcm
        )
        haz_labels = sorted({d.raw_label for d in detections if d.is_hazardous})
        recommendations.append(
            SortingRecommendation(
                intervention_id="isolate_hazard",
                priority="HIGH",
                action_type="hazard",
                title=f"Isolate {hazardous_count} hazardous item(s) immediately",
                detail=(
                    f"Pull {', '.join(haz_labels)} from the conveyor stream and route to "
                    "certified e-waste collection to avoid equipment damage or fire hazards."
                ),
                affected_category="Contaminated/Trash",
                affected_count=hazardous_count,
                estimated_purity_gain=round(max(0.0, next_score - cur_score), 1),
                estimated_mre_gain=round(max(0.0, next_mre - cur_mre), 1),
                effort_level="HazMat",
                destination_bin="Certified E-Waste / HazMat Bin",
            )
        )
        cur_total, cur_score, cur_mre, cur_haz = next_total, next_score, next_mre, False
        stages.append(
            SimulationStage(
                stage="Remove Hazardous",
                quality_score=next_score,
                single_stream_purity=next_ss,
                recyclable_purity=next_rec,
                material_recovery_efficiency=next_mre,
                contamination_rate=next_contam,
                remaining_items=cur_total,
                description=f"Isolated {hazardous_count} hazardous/e-waste item(s).",
            )
        )

    # Step 2: Remove non-recyclable / organic trash
    non_haz_trash = non_recyclable_count - hazardous_count
    if non_haz_trash > 0:
        trash_labels = sorted(
            {d.raw_label for d in detections if d.category == "Contaminated/Trash" and not d.is_hazardous}
        )
        next_total = max(0, cur_total - non_haz_trash)
        ns, fcm = _stream_mix_flags(cur_clean_map)
        next_score, next_ss, next_rec, next_contam, next_mre = _compute_quality_metrics(
            cur_clean, cur_dom, next_total, cur_haz, ns, fcm
        )
        recommendations.append(
            SortingRecommendation(
                intervention_id="remove_trash",
                priority="HIGH",
                action_type="remove_trash",
                title=f"Remove {non_haz_trash} non-recyclable/trash item(s)",
                detail=(
                    f"Divert {', '.join(trash_labels)} out of the recyclable batch to prevent "
                    "bale rejection and secondary contamination."
                ),
                affected_category="Contaminated/Trash",
                affected_count=non_haz_trash,
                estimated_purity_gain=round(max(0.0, next_score - cur_score), 1),
                estimated_mre_gain=round(max(0.0, next_mre - cur_mre), 1),
                effort_level="Quick Pick",
                destination_bin="Compost / General Waste",
            )
        )
        cur_total, cur_score, cur_mre = next_total, next_score, next_mre
        stages.append(
            SimulationStage(
                stage="Remove Trash/Organic",
                quality_score=next_score,
                single_stream_purity=next_ss,
                recyclable_purity=next_rec,
                material_recovery_efficiency=next_mre,
                contamination_rate=next_contam,
                remaining_items=cur_total,
                description=f"Diverted {non_haz_trash} organic/non-recyclable item(s).",
            )
        )

    # Step 3: Handle surface-contaminated / soiled recyclables
    if surface_soiled_count > 0:
        for cat in CORE_CATEGORIES:
            if cat in RECYCLABLE_CATEGORIES and contam_counts[cat] > 0:
                cnt = contam_counts[cat]
                if treat_soiled_as_discard:
                    next_total = max(0, cur_total - cnt)
                    next_clean = cur_clean
                    next_dom = cur_dom
                    action_verb = "Remove"
                    effort = "Quick Pick"
                    dest = "General Waste / Re-wash"
                    action_detail = (
                        f"Remove {cnt} surface-contaminated {cat} item(s) — "
                        "rinse thoroughly before re-entry or divert to landfill."
                    )
                else:
                    next_total = cur_total
                    next_clean = cur_clean + cnt
                    next_dom = cur_dom + (cnt if cat == dominant_stream else 0)
                    cur_clean_map[cat] = cur_clean_map.get(cat, 0) + cnt
                    action_verb = "Rinse & recover"
                    effort = "Wash & Re-route"
                    dest = f"Rinse Station → {cat} Bin"
                    action_detail = (
                        f"Rinse {cnt} soiled/unemptied {cat} item(s) to eliminate food/liquid "
                        "residue and recover them into the clean recycling stream."
                    )

                ns, fcm = _stream_mix_flags(cur_clean_map)
                next_score, next_ss, next_rec, next_contam, next_mre = _compute_quality_metrics(
                    next_clean, next_dom, next_total, cur_haz, ns, fcm
                )
                recommendations.append(
                    SortingRecommendation(
                        intervention_id=f"soiled_{cat.lower()}",
                        priority="HIGH",
                        action_type="remove_soiled",
                        title=f"{action_verb} {cnt} contaminated {cat} item(s)",
                        detail=action_detail,
                        affected_category=cat,
                        affected_count=cnt,
                        estimated_purity_gain=round(max(0.0, next_score - cur_score), 1),
                        estimated_mre_gain=round(max(0.0, next_mre - cur_mre), 1),
                        effort_level=effort,
                        destination_bin=dest,
                    )
                )
                cur_total, cur_clean, cur_dom, cur_score, cur_mre = (
                    next_total, next_clean, next_dom, next_score, next_mre
                )

        ns, fcm = _stream_mix_flags(cur_clean_map)
        _, s_ss, s_rec, s_contam, s_mre = _compute_quality_metrics(
            cur_clean, cur_dom, cur_total, cur_haz, ns, fcm
        )
        stages.append(
            SimulationStage(
                stage="Handle Soiled Items" if treat_soiled_as_discard else "Rinse & Recover Soiled",
                quality_score=cur_score,
                single_stream_purity=s_ss,
                recyclable_purity=s_rec,
                material_recovery_efficiency=s_mre,
                contamination_rate=s_contam,
                remaining_items=cur_total,
                description=(
                    f"Removed {surface_soiled_count} soiled recyclable(s) from the clean batch."
                    if treat_soiled_as_discard
                    else f"Rinsed and recovered {surface_soiled_count} soiled recyclable(s)."
                ),
            )
        )

    # Step 4: Separate mixed recyclable streams into dedicated bins
    rerouted_items = 0
    if is_mixed_batch and dominant_stream:
        for m_cat in mixed_streams:
            m_cnt = cur_clean_map.get(m_cat, 0)
            if m_cnt <= 0:
                continue
            next_total = max(0, cur_total - m_cnt)
            next_clean = max(0, cur_clean - m_cnt)
            cur_clean_map[m_cat] = 0
            ns, fcm = _stream_mix_flags(cur_clean_map)
            next_score, next_ss, next_rec, next_contam, next_mre = _compute_quality_metrics(
                next_clean, cur_dom, next_total, cur_haz, ns, fcm
            )
            recommendations.append(
                SortingRecommendation(
                    intervention_id=f"separate_{m_cat.lower()}",
                    priority="MEDIUM",
                    action_type="separate_stream",
                    title=f"Separate {m_cnt} {m_cat} item(s) from {dominant_stream} batch",
                    detail=(
                        f"Route {m_cnt} clean {m_cat} item(s) into the dedicated {m_cat} bin "
                        f"to preserve single-stream {dominant_stream} bale purity."
                    ),
                    affected_category=m_cat,
                    affected_count=m_cnt,
                    estimated_purity_gain=round(max(0.0, next_score - cur_score), 1),
                    estimated_mre_gain=round(max(0.0, next_mre - cur_mre), 1),
                    effort_level="Manual Sort",
                    destination_bin=f"Dedicated {m_cat} Bin",
                )
            )
            rerouted_items += m_cnt
            cur_total, cur_clean, cur_score, cur_mre = next_total, next_clean, next_score, next_mre

        ns, fcm = _stream_mix_flags(cur_clean_map)
        _, f_ss, f_rec, f_contam, f_mre = _compute_quality_metrics(
            cur_clean, cur_dom, cur_total, cur_haz, ns, fcm
        )
        stages.append(
            SimulationStage(
                stage="After Sorting (Pure)",
                quality_score=cur_score,
                single_stream_purity=f_ss,
                recyclable_purity=f_rec,
                material_recovery_efficiency=f_mre,
                contamination_rate=f_contam,
                remaining_items=cur_total,
                description=(
                    f"Separated {rerouted_items} minority-stream item(s) into dedicated bins, "
                    f"leaving {cur_dom} pure {dominant_stream} item(s)."
                ),
            )
        )
    elif len(stages) > 1:
        stages[-1].stage = "After Sorting"

    if not recommendations:
        recommendations.append(
            SortingRecommendation(
                intervention_id="keep_clean",
                priority="LOW",
                action_type="keep",
                title=f"Clean single-stream {dominant_stream} batch — ready to bale",
                detail=(
                    f"All {total} detected {dominant_stream} item(s) are free of visible "
                    "contamination and cross-material mixing. Direct baling recommended."
                ),
                affected_category=dominant_stream or "All",
                affected_count=total,
                estimated_purity_gain=0.0,
                estimated_mre_gain=0.0,
                effort_level="None",
                destination_bin=f"{dominant_stream} Baling Line",
            )
        )

    after_stage = stages[-1]
    diverted_items = non_recyclable_count + (surface_soiled_count if treat_soiled_as_discard else 0)

    # Sustainability impact (Before vs After across the entire incoming batch)
    total_batch_mass_kg = sum(
        cnt * AVG_ITEM_WEIGHT_KG.get(cat, 0.05) for cat, cnt in category_counts.items()
    )
    # After sorting, every clean recyclable (including rerouted secondary streams) enters a pure bin!
    after_clean_all = dict(clean_recyclable_counts)
    if not treat_soiled_as_discard:
        for cat in RECYCLABLE_CATEGORIES:
            after_clean_all[cat] = after_clean_all.get(cat, 0) + contam_counts.get(cat, 0)
    impact_before = _estimate_sustainability(clean_recyclable_counts, total_batch_mass_kg, mre_before)
    impact_after = _estimate_sustainability(after_clean_all, total_batch_mass_kg, after_stage.material_recovery_efficiency)

    # Decision-Ready Executive Summary
    if verdict == "ACCEPTED":
        decision_summary = (
            f"This batch achieves a **{q_before:.1f}% Quality Score (Grade {grade})** with "
            f"**{mre_before:.1f}% Material Recovery Efficiency** and meets thresholds for direct "
            f"**{dominant_stream}** baling."
        )
    else:
        top_actions = "; ".join(r.title.lower() for r in recommendations[:3])
        decision_summary = (
            f"Incoming batch is **{verdict}** for direct baling (**{q_before:.1f}% Quality Score, Grade {grade}**, "
            f"**{mre_before:.1f}% MRE**). Executing recommended interventions ({top_actions}) lifts "
            f"single-stream purity from **{ss_before:.1f}% → {after_stage.single_stream_purity:.1f}% "
            f"({after_stage.single_stream_purity - ss_before:+.1f}%)** and recovery efficiency to "
            f"**{after_stage.material_recovery_efficiency:.1f}%**."
        )

    return BatchAnalysis(
        total_items=total,
        category_counts=category_counts,
        category_percentages=category_percentages,
        clean_category_counts=clean_counts,
        contaminated_category_counts=contam_counts,
        raw_label_counts=raw_label_counts,
        clean_recyclable_count=clean_recyclable_total,
        surface_soiled_count=surface_soiled_count,
        non_recyclable_count=non_recyclable_count,
        hazardous_count=hazardous_count,
        dominant_stream=dominant_stream,
        dominant_clean_count=dominant_clean_count,
        mixed_streams=mixed_streams,
        is_mixed_batch=is_mixed_batch,
        mix_severity=mix_severity,
        segregation_status=seg_status,
        segregation_issues=seg_issues,
        has_contamination=has_contamination,
        recyclable_purity_pct=rec_before,
        single_stream_purity_pct=ss_before,
        contamination_pct=contam_before,
        material_recovery_efficiency_pct=mre_before,
        quality_score=q_before,
        quality_grade=grade,
        quality_label=label,
        bale_verdict=verdict,
        bale_verdict_detail=v_detail,
        decision_summary=decision_summary,
        recommendations=recommendations,
        simulation_stages=stages,
        before_score=q_before,
        after_score=after_stage.quality_score,
        score_improvement=round(after_stage.quality_score - q_before, 1),
        before_purity=ss_before,
        after_purity=after_stage.single_stream_purity,
        purity_improvement=round(after_stage.single_stream_purity - ss_before, 1),
        before_mre=mre_before,
        after_mre=after_stage.material_recovery_efficiency,
        mre_improvement=round(after_stage.material_recovery_efficiency - mre_before, 1),
        diverted_items=diverted_items,
        rerouted_items=rerouted_items,
        recovered_dominant_items=cur_dom,
        diversity_index=diversity,
        impact_before=impact_before,
        impact_after=impact_after,
    )


# ---------------------------------------------------------------------------
# Interactive "What-If" Intervention Simulator
# ---------------------------------------------------------------------------

def simulate_selected_interventions(
    analysis: BatchAnalysis,
    selected_ids: Set[str],
    treat_soiled_as_discard: bool = True,
) -> Dict[str, object]:
    """
    Simulate exact post-sorting batch outcomes when only a chosen subset of
    targeted sorting interventions are executed.
    """
    clean_map = {c: analysis.clean_category_counts[c] for c in RECYCLABLE_CATEGORIES}
    rem_hazard = analysis.hazardous_count
    rem_trash = analysis.non_recyclable_count - analysis.hazardous_count
    rem_soiled = {c: analysis.contaminated_category_counts[c] for c in RECYCLABLE_CATEGORIES}

    dom = analysis.dominant_stream
    dom_clean = clean_map.get(dom, 0) if dom else 0

    for rec in analysis.recommendations:
        if rec.intervention_id not in selected_ids:
            continue
        if rec.action_type == "hazard":
            rem_hazard = 0
        elif rec.action_type == "remove_trash":
            rem_trash = 0
        elif rec.action_type == "remove_soiled":
            cat = rec.affected_category
            cnt = rem_soiled.get(cat, 0)
            rem_soiled[cat] = 0
            if not treat_soiled_as_discard and cnt > 0:
                clean_map[cat] = clean_map.get(cat, 0) + cnt
                if cat == dom:
                    dom_clean += cnt
        elif rec.action_type == "separate_stream":
            cat = rec.affected_category
            clean_map[cat] = 0

    rem_clean_total = sum(clean_map.values())
    rem_soiled_total = sum(rem_soiled.values())
    rem_total = rem_clean_total + rem_soiled_total + rem_trash + rem_hazard

    ns, fcm = _stream_mix_flags(clean_map)
    score, ss_purity, rec_purity, contam_pct, mre = _compute_quality_metrics(
        clean_recyclables=rem_clean_total,
        clean_dominant=dom_clean,
        total_items=rem_total,
        hazardous_present=(rem_hazard > 0),
        num_clean_streams=ns,
        has_fiber_container_mix=fcm,
    )
    grade, label = _grade_score(score, rem_total > 0)
    verdict, _ = _compute_bale_verdict(rem_total, contam_pct, ss_purity, rem_hazard)

    return {
        "remaining_items": rem_total,
        "quality_score": score,
        "quality_grade": grade,
        "quality_label": label,
        "single_stream_purity": ss_purity,
        "recyclable_purity": rec_purity,
        "contamination_rate": contam_pct,
        "mre_pct": mre,
        "bale_verdict": verdict,
        "delta_score": round(score - analysis.before_score, 1),
        "delta_purity": round(ss_purity - analysis.before_purity, 1),
        "delta_mre": round(mre - analysis.before_mre, 1),
    }


# ---------------------------------------------------------------------------
# Bounding Box + Surface Contamination Heatmap Renderer
# ---------------------------------------------------------------------------

def draw_annotated_image(
    image_pil: Image.Image,
    detections: List[Detection],
    show_stain_heatmap: bool = False,
) -> Image.Image:
    """Draw clean, color-coded bounding boxes, labels, and optional stain heatmap."""
    canvas = np.array(image_pil.convert("RGB")).copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.2, max(h, w) / 900.0))
    thickness = max(2, int(round(2.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 * scale
    font_thick = max(1, int(round(1.6 * scale)))

    if show_stain_heatmap:
        overlay = canvas.copy()
        for det in detections:
            if not det.surface_soiled:
                continue
            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            dx = int((x2 - x1) * 0.14)
            dy = int((y2 - y1) * 0.14)
            rx1, ry1, rx2, ry2 = x1 + dx, y1 + dy, x2 - dx, y2 - dy
            if rx2 - rx1 < 16 or ry2 - ry1 < 16:
                continue
            roi = canvas[ry1:ry2, rx1:rx2]
            mask, _, _, _ = _compute_stain_mask(roi)
            # Highlight detected surface-stain patches in translucent red/orange
            roi_ov = overlay[ry1:ry2, rx1:rx2]
            roi_ov[mask] = (239, 68, 68)
        canvas = cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0)

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        rgb = CATEGORY_COLORS_RGB.get(det.category, (100, 116, 139))
        box_color = (220, 38, 38) if (det.is_hazardous or det.surface_soiled) else rgb

        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness)

        tag = f"{det.category} {det.confidence * 100:.0f}%"
        if det.is_hazardous:
            tag += " [HAZARD]"
        elif det.surface_soiled:
            tag += " [SOILED]"
        elif det.raw_label.lower() != det.category.lower():
            tag = f"{det.category} ({det.raw_label}) {det.confidence * 100:.0f}%"

        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, font_thick)
        pad_x, pad_y = int(6 * scale), int(4 * scale)
        label_y1 = y1 - th - baseline - 2 * pad_y
        if label_y1 < 0:
            label_y1 = y1
            label_y2 = y1 + th + baseline + 2 * pad_y
        else:
            label_y2 = y1

        label_x2 = min(w - 1, x1 + tw + 2 * pad_x)
        cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), box_color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + pad_x, label_y2 - baseline - pad_y),
            font,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    return Image.fromarray(canvas)
