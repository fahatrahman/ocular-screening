# Ocular Disease Screening -- Capstone Web App

FastAPI + SQLite web app that lets a logged-in user upload a retinal fundus image
and get a predicted class (out of 7 eye conditions), a confidence breakdown, a
Grad-CAM explainability overlay, and a non-fundus-image sanity check -- all backed
by the trained CNN+Transformer fusion models from `Fusion/`.

## 1. Install

```bash
cd webapp
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Add the trained model files

Copy **both** files for whichever model you're deploying into `data/checkpoints/`:

- The `.pth` checkpoint (must be the new bundled format: `{state_dict, class_to_idx,
  class_names}` -- see `Fusion/CLAUDE.md`)
- Its matching `.npz` OOD reference file

For the two current finalists:

```
data/checkpoints/ConvNeXt_SwinT_Fusion_01_clahe_roi_best_stage2_model.pth
data/checkpoints/ConvNeXt_SwinT_Fusion_01_clahe_roi_ood_reference.npz

data/checkpoints/ConvNeXt_ViTS16_Fusion_03_clahe_roi_gamma_median_best_stage3_model.pth
data/checkpoints/ConvNeXt_ViTS16_Fusion_03_clahe_roi_gamma_median_ood_reference.npz
```

(Source: `Results for website/<config> results/`.)

**Note on SwinT-01**: deploying `best_stage2_model.pth` (Fine-tune Stage 1) rather
than `best_stage3_model.pth` (Stage 2) -- analysis of the retrained run showed Stage
2 overfit for this specific config (validation loss rose while training accuracy kept
climbing) and FT1 scored higher on both accuracy and balanced accuracy. See
`Fusion/CLAUDE.md` "Known results" for the numbers.

## 3. Choose which model is active

Set the `ACTIVE_MODEL` environment variable to one of the keys in
`app/config.py`'s `MODEL_REGISTRY` (currently `convnext_swint_01` or
`convnext_vits16_03`). Defaults to `convnext_swint_01` if unset.

```bash
export ACTIVE_MODEL=convnext_swint_01   # or convnext_vits16_03
```

To add a third trained model later: add one new entry to `MODEL_REGISTRY` in
`app/config.py` (checkpoint filename, ood reference filename, preprocessing variant,
cnn backbone, transformer) -- no other code changes needed.

## 4. Run

```bash
uvicorn app.main:app --reload --port 8000
```

Visit http://localhost:8000

## 5. Project layout

```
webapp/
  app/
    config.py         # MODEL_REGISTRY -- the one place model choice lives
    preprocessing.py  # exact CLAHE/ROI/gamma/median pipeline, verbatim from preprocessing_2.ipynb
    ml_model.py        # LocalGlobalFusionNet, ported from build_fusion_notebooks.py
    inference.py        # loads model once at startup; predict() -> class + confidence + Grad-CAM + OOD gate
    auth.py               # password hashing + signed session cookies
    database.py            # SQLAlchemy engine/session (SQLite by default)
    models.py                # User, Scan ORM models
    main.py                    # FastAPI routes
    templates/                    # Jinja2 HTML
    static/style.css                 # all styling
  data/
    checkpoints/    # .pth + .npz files go here (not committed -- see step 2)
    uploads/           # per-user uploaded images + Grad-CAM overlays (created at runtime)
    app.db                # SQLite database (created at runtime)
  requirements.txt
```

## 6. Known gaps / next steps (see website_plan.md for full detail)

- PDF report download -- not yet implemented.
- Trend charts on the dashboard -- basic per-class counts are shown; a proper
  Chart.js time-series view is still planned.
- Attention-rollout as a second explainability view alongside Grad-CAM -- not yet
  wired up (code already exists in the training notebooks, just not ported here yet).
- Deployment (Hugging Face Spaces + Neon Postgres) -- not yet done; this is still a
  local-only setup.
