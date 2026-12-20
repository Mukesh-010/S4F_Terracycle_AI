# TerraCycle AI — Intelligent Waste Quality & Recycling Assistant


## Problem Statement
> Conventional waste classification systems primarily identify basic material categories such as plastic, paper, metal, and glass, but often lack comprehensive batch-level recycling quality assessment and actionable sorting guidance. Surface contamination, mixed materials, and improper waste segregation can reduce recyclable material purity and material recovery efficiency. TerraCycle AI proposes a computer vision-based intelligent recycling assistant that classifies waste materials, detects visible contamination, evaluates overall batch quality, and recommends targeted sorting interventions. Additionally, the system simulates potential improvements in recyclable purity following sorting, supporting data-driven recycling decisions and sustainable waste management.

## Problem Statement → Feature Mapping
| Objective | Implementation | File |
| --- | --- | --- |
| Classify waste materials | YOLOv8n detector with pretrained 12-class waste checkpoint (`models/yolov8n_waste.pt`) and automatic mapping for 28-class WaRP-D / 6-class / COCO schemas | `analyzer.py`, `app.py` |
| Detect visible surface contamination | Material-calibrated OpenCV HSV/LAB stain & blotchiness detector + optional red stain-patch heatmap overlay | `analyzer.py` |
| Detect mixed waste & improper segregation | Flags multi-stream mixing, Shannon diversity, dry-fiber vs. container conflicts, trash & hazardous co-mingling | `analyzer.py` |
| Batch-level quality & MRE | Overall Quality Score (0–100%, Grade A–F), Bale Acceptance Verdict (`ACCEPTED`/`CONDITIONAL`/`REJECTED`), and Material Recovery Efficiency (`MRE %`) | `analyzer.py`, `app.py` |
| Targeted sorting interventions | Prioritized `HIGH`/`MEDIUM`/`LOW` actions with effort tier, destination bin, and estimated Quality & MRE gains | `analyzer.py`, `app.py` |
| Post-sorting purity simulation | Staged Before vs. After simulation chart + interactive **What-If** intervention checkboxes + illustrative landfill diversion & CO₂e estimates | `analyzer.py`, `app.py` |
| Conventional vs. TerraCycle comparison | Side-by-side comparison showing value added over basic waste classifiers | `app.py` |
| Decision-ready exports | Downloadable Detection CSV, Batch Report JSON, and Executive Summary Markdown | `app.py` |

## Scoring Formulas
- **Quality Score (0–100%):**
  `Score = clip(0.60 × Recyclable_Purity + 0.40 × Single_Stream_Purity - P_hazard, 0, 100)`
- **Material Recovery Efficiency (MRE %):**
  `MRE = clip(Recyclable_Purity - D_contam - D_mix - D_fiber_container - D_hazard, 0, 100)`

## Note on Base Repository Weights
The upstream GitHub repository includes the Kaggle WaRP-D training notebook (`waste-recycle-plant-yolo-v8.ipynb`) and training plots (`Results/`), but no committed `.pt` weights. TerraCycle AI downloads a pretrained 12-class YOLOv8n waste checkpoint (`kendrickfff/waste-classification-yolov8-ken`) to `models/yolov8n_waste.pt` and supports uploading any custom WaRP-D `best.pt` directly in the Streamlit sidebar.

## Run Locally (Windows PowerShell)
```powershell
cd "C:\Users\Mukesh .M\.gemini\antigravity\scratch\TerraCycle-AI-YOLO"
.\venv\Scripts\Activate.ps1
streamlit run app.py
```
Open **http://localhost:8501**.
