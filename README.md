# TerraCycle AI — Intelligent Waste Quality & Recycling Assistant

TerraCycle AI is a computer vision-based waste quality assessment and recycling decision-support web application built with **Python, PyTorch, Ultralytics YOLO, OpenCV, Streamlit, and Altair**.

Unlike conventional waste classifiers that only identify isolated material labels (plastic, paper, metal, glass), TerraCycle AI evaluates complete waste batches, flags visible surface contamination and improper segregation, recommends prioritized sorting interventions, and simulates post-sorting purity improvements.

## Key Features

- **Multi-Material Waste Detection:** Single and multi-image batch upload (`JPG`, `PNG`, `WEBP`) using a pretrained 12-class waste-detection checkpoint (`models/yolov8n_waste.pt` — internally `YOLO11l`, 25.32M parameters, embedded validation `mAP@50 = 84.47%`) mapped into 6 core recycling streams (`Plastic`, `Paper`, `Cardboard`, `Metal`, `Glass`, `Contaminated/Trash`). Also supports custom `.pt` uploads (e.g., 28-class WaRP-D weights).
- **Surface Contamination Screening:** Material-calibrated OpenCV HSV and CIE LAB colour-space heuristic with an optional translucent red residue overlay inside detected recyclable bounding boxes.
- **Segregation & Mixed-Waste Diagnostics:** Detects multi-stream mixing (Shannon diversity index), dry-fiber (`Paper`/`Cardboard`) vs. rigid container (`Plastic`/`Metal`/`Glass`) conflicts, co-mingled trash, and hazardous items (`battery`).
- **Batch Quality Score & Estimated MRE:** Computes a clamped `0–100%` Batch Quality Score (`Grades A–F`), Estimated Material Recovery Efficiency (`MRE %`, simulated), and Bale Acceptance Verdict (`ACCEPTED`, `CONDITIONAL`, or `REJECTED`).
- **Targeted Sorting Interventions & What-If Simulator:** Generates prioritized `HIGH`/`MEDIUM`/`LOW` sorting steps with effort tiers and destination bins. Operators can toggle individual actions live to simulate post-sorting purity and illustrative sustainability estimates (recoverable mass, landfill diversion, and CO₂e avoided).
- **Reports & Exports:** Downloadable Detection Log (`CSV`), Batch Quality Report (`JSON`), and Executive Summary (`Markdown`).

## Project Structure

- `app.py` — 6-tab Streamlit web dashboard
- `analyzer.py` — Label mapping, HSV/LAB stain analysis, segregation audit, Quality Score / MRE formulas, and What-If simulator
- `models/yolov8n_waste.pt` — Pretrained 12-class waste detection checkpoint
- `sample_inputs/` — Default 3-image demo batch
- `test_inputs/` — 7 curated real-world test images covering clean, soiled, mixed, organic, and hazardous battery scenarios
- `requirements.txt` — Python dependencies

## How to Run Locally

### 1. Clone the repository
```bash
git clone <https://github.com/Mukesh-010/S4F_Terracycle_AI.git>
cd TerraCycle-AI-YOLO
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

*(Note: For CPU-only machines, install the PyTorch CPU wheel first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`)*

### 4. Launch the Streamlit application
```bash
python -m streamlit run app.py --server.port 8501
```

Open **http://localhost:8501** in your browser. A 3-image default batch loads automatically from `sample_inputs/`, or you can upload any image from `test_inputs/` (or your own photos).

## Notes

- All processing runs locally in memory with no external database or cloud API required.
- Post-sorting purity/MRE values represent simulated What-If outcomes assuming removal or rerouting of flagged items; sustainability figures are illustrative estimates based on average item weights and recycling emission factors.
- Surface contamination screening uses an OpenCV HSV/LAB colour-space heuristic rather than a separately trained contamination classifier.
- Built using pretrained weights from `kendrickfff/waste-classification-yolov8-ken` (Hugging Face)
