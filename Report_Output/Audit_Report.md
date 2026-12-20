# TerraCycle AI — Evidence-Based Project Audit Report

**Audited Project Path:** `D:\4S4F\TerraCycle-AI-YOLO`  
**Original Presentation (Preserved as Backup):** `Report_Output/TerraCycle_AI_Minimal_Deck.pptx`  
**Revised Deliverables:** `Report_Output/TerraCycle_AI_Minimal_Deck_Revised.pptx`, `Report_Output/TerraCycle_AI_Minimal_Deck_Revised.pdf`  
**Code Changes Made:** None (per audit instructions — documentation & slides only).

---

## Critical Disambiguation: Two Separate Projects Exist on Disk

Before auditing individual slides, a filesystem check revealed **two completely separate TerraCycle AI folders**:

| Project Folder | Stack & Models | Primary Metric Source |
| --- | --- | --- |
| **`D:\4S4F\TerraCycle-AI-YOLO`** *(Active Audited Project)* | **Streamlit (`app.py`) + PyTorch Ultralytics + OpenCV (`analyzer.py`)**, single detector `models/yolov8n_waste.pt` (internally **YOLO11l**, 12 classes, 25.32M params) | Embedded checkpoint `train_metrics` (`mAP@50 = 84.47%`) + upstream `Results/results.csv` (WaRP-D 28-class, peak `48.67%`) |
| `C:\Users\Mukesh .M\.gemini\antigravity\scratch\TerraCycle_AI` *(Separate Older Project)* | **Flask + ONNX** (`material_classifier.onnx`, `waste_detector.onnx`, `classifier_labels.json`) | `models/evaluation_summary.json` (TACO 6-class test set: `~18.80% mAP@50`, etc.) |

**Important Evidence Decision:** The audit prompt referenced `evaluation_summary.json`, Flask, ONNX, and TACO 6-class metrics — **none of which exist inside `D:\4S4F\TerraCycle-AI-YOLO`**. Per strict evidence rules (*"do not introduce any new models or unverified data"*), metrics from the separate Flask/ONNX project were **NOT** mixed into the `D:\4S4F\TerraCycle-AI-YOLO` deck. All corrections below strictly verify `D:\4S4F\TerraCycle-AI-YOLO`.

---

## Claim-by-Claim Audit & Corrections Applied

| # | Slide | Original Claim | Evidence / Source Checked | Status | Correction Applied in Revised Deck |
| --- | --- | --- | --- | --- | --- |
| 1 | Slide 6 | `mAP@50 = 84.47%`, `mAP@50–95 = 76.77%`, `Precision = 82.07%`, `Recall = 78.96%` | `torch.load(models/yolov8n_waste.pt)['train_metrics']` (30 epochs, `yolo11l.pt`, `imgsz=640`, trained `2025-06-03`) | **Verified (Validation — Not Independent Local Test)** | Retained exact numbers **and explicitly labeled as embedded checkpoint validation metrics (12 classes, 30 epochs; no independent local test set)**; spelled out `mean Average Precision (mAP)` at first use. |
| 2 | Slide 6 | `"Upstream WaRP-D log peaks at 48.67% mAP@50"` | `Results/results.csv` (100 epochs, peak at epoch 37 = `0.48671`); `waste-recycle-plant-yolo-v8.ipynb` defines 28 WaRP-D classes | **Verified — Needs Context** | Clarified explicitly: separate upstream 28-class WaRP-D packaging dataset reference log (not the active 12-class model). |
| 3 | Slide 6 | 6 recycling streams (incl. batteries); no class table | `model.names` in `models/yolov8n_waste.pt`: `{0:'battery', 1:'biological', 2:'brown-glass', 3:'cardboard', 4:'clothes', 5:'green-glass', 6:'metal', 7:'paper', 8:'plastic', 9:'shoes', 10:'trash', 11:'white-glass'}` | **Verified (`battery` IS an actual class in this `.pt` model)** | Confirmed `battery` (ID 0) exists in active checkpoint. Added full 12-class → 6-stream mapping table in **Appendix A (Slide 11)** noting `clothes`/`shoes` map to `Contaminated/Trash` as non-container textiles. |
| 4 | Slide 5 | Quality Score & MRE formulas without variable definitions, bounds, or worked example | `analyzer.py` `_compute_quality_metrics()` implements both formulas and clamps `[0, 100]` | **Implemented — Under-explained on Slide** | Added concise variable definitions, `[0–100]` bounds, renamed **MRE → "Estimated Recovery Efficiency (MRE, simulated)"**, and added a full numeric worked example (plus step-by-step breakdown in **Appendix A, Slide 11**). |
| 5 | Slide 9 | All scenarios show `100.0%` after sorting | `analyzer.py` `analyze_batch()` & `simulate_selected_interventions()` assume 100% removal of flagged items & minority streams | **Verified Simulation — Clarify Assumption** | Relabeled as **`100.0% [sim]`**; added explicit note: *"Hypothetical what-if simulation assuming perfect removal of flagged items — not measured physical sorting."* Explicitly noted S5 batteries (`3 × battery`) are **diverted to hazardous waste (0% recycled)**. |
| 6 | Slide 7 | Surface contamination detection example (olive-green vs. blue glass) | `analyzer.py` `assess_surface_contamination()` (OpenCV HSV/LAB heuristic, threshold `0.460` at sensitivity `0.45`) | **Verified Heuristic Prototype — Highlight Limits** | Explicitly labeled as **experimental color-threshold heuristic prototype**; noted shadow/refraction false positive (`0.564`), missed blue bottle (no `blue-glass` class), and recommended future learned CNN/segmentation + lighting normalization. |
| 7 | Slide 9 | `"All 10 functional test cases passed"` & `"751.0 ms / image"` | Executed scenario script (`scenario_metrics.json`) on AMD Ryzen 5 5500U, 7.4 GB usable RAM, Win 11, CPU-only, 1 warm-up, 7 images (`624.5–963.2 ms`), 640×640 internal resize. No committed `pytest` suite exists. | **Verified Scripted Checks — Document Details** | Added exact timing environment (`Ryzen 5 5500U CPU, 7.4 GB RAM, 7 images after warm-up, 640×640 resize, ~0.75 s/img`). Replaced bare claim with pointer to **Appendix B (Slide 12)** listing all 10 scripted functional checks (`TC-01`–`TC-10`), explicitly noting no automated `pytest` suite is committed. |
| 8 | Slide 8 | Sustainability figures (Recoverable Mass, Landfill Diversion, CO₂e) | `analyzer.py` `AVG_ITEM_WEIGHT_KG`, `CO2E_SAVED_PER_KG`, `_estimate_sustainability()` | **Implemented Estimates — Clearly Mark** | Clearly labeled all mass/CO₂e figures as *illustrative estimates* based on average item weights and recycling emission-reduction factors (EPA WARM-inspired ranges); not audited facility LCA measurements. |
| 9 | Slide 4 | 4-layer architecture diagram | Verified against `app.py` (Streamlit), `analyzer.py` (OpenCV + analytics), `models/yolov8n_waste.pt` (PyTorch `.pt`). No DB, no cloud, no Docker, no Flask/ONNX. | **Verified — Tightened Labels** | Confirmed labels strictly say **Local Streamlit App**, **PyTorch YOLO11l (`.pt`)**, **Ephemeral In-Memory State**, and **Local File Exports (CSV/JSON/MD)** (no DB/cloud icons or claims). |
| 10 | Slides 1–10 | Acronyms, citations, backup preservation | Visual & editorial check | **Applied** | Preserved `TerraCycle_AI_Minimal_Deck.pptx` as backup. Saved revised 10+2 slide deck & PDF. Spelled out acronyms on first use (`mAP@50`, `MRE`, `IoU`). Added References & Sources on **Appendix B (Slide 12)**. Kept strict **Tahoma + pure black on cream (`#F5F0E6`)** style throughout. |

---

## Minor Code Observations Noted (No Code Modified)
- `models/yolov8n_waste.pt` filename contains `"yolov8n"` while the internal serialized architecture is **`yolo11l.pt`** (`25,319,732` parameters, `51.2 MB`). Renaming or documenting this clearly avoids confusion during viva review.
- No automated `tests/` or `pytest` directory is currently committed in `D:\4S4F\TerraCycle-AI-YOLO`.
- Narrow Streamlit KPI cards visually truncate/wrap long verdicts (`CONDITIONAL` / `ACCEPTED`) on some viewport widths.
- Relocating the folder broke `venv\Scripts\streamlit.exe`'s shebang; launch via `venv\Scripts\python.exe -m streamlit run app.py`.
