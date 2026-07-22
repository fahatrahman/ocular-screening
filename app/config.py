"""
Central configuration, including the MODEL_REGISTRY -- the one place that defines
which trained checkpoints the website knows about and everything needed to use each
one correctly.

Design goal (per explicit user request): swapping which trained model powers the
website should be a one-line change, not a code change. But a checkpoint file alone
isn't enough to safely swap models -- three things have to travel together:

  1. The .pth checkpoint (weights + class_to_idx + class_names, bundled together
     by the retrain-notebook fix -- see Fusion/build_fusion_notebooks.py).
  2. Its matching .npz OOD reference file (the k-NN threshold is calibrated
     per-model; SwinT-01's threshold means nothing against ViTS16-03's feature
     space).
  3. Which preprocessing variant it was trained on (01/02/03/04), and which
     transformer branch (Swin-T vs ViT-S/16) to build the model with, since the
     checkpoint's tensor shapes/names only match the architecture it was trained
     with.

So each entry in MODEL_REGISTRY is a full "profile", not just a filename. Add a new
trained config by adding one new entry here -- nothing else in the app needs to
change.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
UPLOADS_DIR = DATA_DIR / "uploads"
DATABASE_PATH = DATA_DIR / "app.db"

for d in (DATA_DIR, CHECKPOINTS_DIR, UPLOADS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Hosts running on ephemeral storage (e.g. Koyeb's free tier -- no persistent
# volume) wipe data/checkpoints/ on every restart. If a checkpoint is missing
# locally at startup, inference.py downloads it from this public Hugging Face
# model repo instead of failing -- see CLAUDE.md for why the checkpoints
# themselves aren't in the git repo (too large for GitHub).
CHECKPOINTS_REPO_ID = os.environ.get("CHECKPOINTS_REPO_ID", "fahatrahat/ocular-screening-checkpoints")

# ----------------------------------------------------------------------------
# preprocessing variants -- must exactly match Fusion/build_fusion_notebooks.py
# VARIANTS and the real steps in Preprocessing codes/preprocessing_2.ipynb
# ----------------------------------------------------------------------------
PREPROCESSING_STEPS = {
    "01_clahe_roi": ["clahe", "roi"],
    "02_clahe_roi_gamma": ["clahe", "roi", "gamma"],
    "03_clahe_roi_gamma_median": ["clahe", "roi", "gamma", "median"],
    # 04 is the augmentation variant -- augmentation only applies at *train* time
    # (random rotation/color jitter), so at inference its preprocessing is
    # identical to 03.
    "04_clahe_roi_gamma_median_augmentation": ["clahe", "roi", "gamma", "median"],
}

# Human-readable label + description per step, used on the About page.
# Only the steps in the ACTIVE model's own variant are ever shown there --
# never all four unconditionally -- so the page never claims a step the
# deployed model doesn't actually run.
PREPROCESSING_STEP_INFO = {
    "clahe": {
        "label": "CLAHE Contrast",
        "description": "Enhances local contrast in the image's lightness channel, making fine detail more visible.",
    },
    "roi": {
        "label": "ROI Crop",
        "description": "Crops tightly to the fundus region, removing the black border around the image.",
    },
    "gamma": {
        "label": "Gamma Correction",
        "description": "Automatically brightens or darkens the image to a consistent target brightness.",
    },
    "median": {
        "label": "Median Filter",
        "description": "Removes small speckle noise from the image while preserving sharp edges.",
    },
}

# Human-readable label for the raw evaluation-stage keys stored in
# MODEL_REGISTRY[...]["measured_metrics"]["stage"].
STAGE_LABELS = {
    "baseline": "Baseline",
    "fine_tuning_stage_1_tta": "Fine-tune Stage 1 (TTA)",
    "fine_tuning_stage_2_tta": "Fine-tune Stage 2 (TTA)",
}

# ----------------------------------------------------------------------------
# model registry -- one entry per trained config the website can serve.
# `key` is what ACTIVE_MODEL below selects.
# ----------------------------------------------------------------------------
MODEL_REGISTRY = {
    "convnext_swint_01": {
        "label": "ConvNeXt-Tiny + Swin-T (variant 01, clahe+roi) -- Fine-tune Stage 1",
        "cnn_backbone": "ConvNeXt-Tiny",
        "transformer": "Swin-T",
        "preprocessing_variant": "01_clahe_roi",
        # NOTE: analysis of the retrained run showed Stage-2 (FT2) overfit for this
        # config -- FT1 (best_stage2_model.pth) scored higher on both accuracy and
        # balanced accuracy. Deploying the FT1 checkpoint deliberately, not the
        # final stage, for that reason. See CLAUDE.md "Known results" for the numbers.
        "checkpoint_filename": "ConvNeXt_SwinT_Fusion_01_clahe_roi_best_stage2_model.pth",
        "ood_reference_filename": "ConvNeXt_SwinT_Fusion_01_clahe_roi_ood_reference.npz",
        "measured_metrics": {
            "stage": "fine_tuning_stage_1_tta",
            "accuracy": 0.826530612244898,
            "balanced_accuracy": 0.8254883366424762,
        },
    },
    "convnext_vits16_03": {
        "label": "ConvNeXt-Tiny + ViT-S/16 (variant 03, clahe+roi+gamma+median) -- Fine-tune Stage 2",
        "cnn_backbone": "ConvNeXt-Tiny",
        "transformer": "ViT-S/16",
        "preprocessing_variant": "03_clahe_roi_gamma_median",
        "checkpoint_filename": "ConvNeXt_ViTS16_Fusion_03_clahe_roi_gamma_median_best_stage3_model.pth",
        "ood_reference_filename": "ConvNeXt_ViTS16_Fusion_03_clahe_roi_gamma_median_ood_reference.npz",
        "measured_metrics": {
            "stage": "fine_tuning_stage_2_tta",
            "accuracy": 0.8220663265306123,
            "balanced_accuracy": 0.8188469196568811,
        },
    },
}

# Which registry entry is actually live. Change this one line (or set the
# ACTIVE_MODEL env var) to swap models -- nothing else needs to change.
ACTIVE_MODEL = os.environ.get("ACTIVE_MODEL", "convnext_swint_01")

if ACTIVE_MODEL not in MODEL_REGISTRY:
    raise ValueError(
        f"ACTIVE_MODEL={ACTIVE_MODEL!r} is not in MODEL_REGISTRY. "
        f"Available: {list(MODEL_REGISTRY.keys())}"
    )


def get_active_model_config():
    """Returns the active model's full profile, with checkpoint/npz resolved to
    absolute paths under data/checkpoints/."""
    cfg = dict(MODEL_REGISTRY[ACTIVE_MODEL])
    cfg["key"] = ACTIVE_MODEL
    cfg["checkpoint_path"] = CHECKPOINTS_DIR / cfg["checkpoint_filename"]
    cfg["ood_reference_path"] = CHECKPOINTS_DIR / cfg["ood_reference_filename"]
    cfg["preprocessing_steps"] = PREPROCESSING_STEPS[cfg["preprocessing_variant"]]
    return cfg


# ----------------------------------------------------------------------------
# class labels -- confirmed identical across every checkpoint (alphabetical,
# from ImageFolder): A, C, D, G, H, M, N
# ----------------------------------------------------------------------------
CLASS_FULL_NAMES = {
    "A": "AMD (Age-related Macular Degeneration)",
    "C": "Cataract",
    "D": "Diabetic Retinopathy",
    "G": "Glaucoma",
    "H": "Hypertension(-related retinopathy)",
    "M": "Myopia",
    "N": "Normal",
}

# General educational information shown alongside a prediction on the scan
# result page. Unlike everything else in this file, this is hand-written
# (not measured/sourced from the model or dataset) -- kept deliberately short,
# factual, and non-diagnostic. No entry for "N" (Normal), since there's no
# condition to describe. See CLAUDE.md section 0 for why this is normally
# avoided on this project, and the scan_detail route for why it was added.
CLASS_DESCRIPTIONS = {
    "A": {
        "description": (
            "A common age-related condition that damages the macula, the part of the retina "
            "responsible for sharp, central vision. It develops slowly and mainly affects people "
            "over 50. There are two forms: dry (more common, gradual) and wet (rarer, faster-"
            "progressing, caused by abnormal blood vessel growth)."
        ),
        "symptoms": [
            "Blurred or fuzzy central vision",
            "Straight lines appearing wavy or distorted",
            "A dark or empty area in the center of vision",
            "Difficulty recognizing faces",
            "Reduced color intensity",
        ],
    },
    "C": {
        "description": (
            "A clouding of the eye's naturally clear lens, which scatters light and prevents it "
            "from focusing properly on the retina. It usually develops slowly with age, though it "
            "can also result from injury, certain medications, or other health conditions. It's "
            "one of the most common and treatable causes of vision loss worldwide."
        ),
        "symptoms": [
            "Cloudy, blurry, or dim vision",
            "Increased sensitivity to glare, especially at night",
            "Faded or yellowed colors",
            "Seeing halos around lights",
            "Frequent changes in eyeglass prescription",
        ],
    },
    "D": {
        "description": (
            "Damage to the retina's blood vessels caused by prolonged high blood sugar, a "
            "complication of diabetes. Early stages often have no noticeable symptoms, which is "
            "why regular screening matters -- if untreated, it can progress to more severe stages "
            "that threaten vision."
        ),
        "symptoms": [
            "Blurred or fluctuating vision",
            "Dark spots or \"floaters\" in the field of view",
            "Poor night vision",
            "Colors appearing washed out",
            "Sudden vision loss (in advanced cases)",
        ],
    },
    "G": {
        "description": (
            "A group of eye conditions that damage the optic nerve, often (but not always) linked "
            "to elevated pressure inside the eye. It typically progresses slowly and painlessly, "
            "affecting peripheral vision before central vision -- which is why it's sometimes "
            "called the \"silent thief of sight.\""
        ),
        "symptoms": [
            "Gradual loss of peripheral (side) vision",
            "Tunnel vision in later stages",
            "Blurred vision",
            "Halos around lights",
            "Eye pain or pressure (in acute cases)",
        ],
    },
    "H": {
        "description": (
            "Damage to the retinal blood vessels caused by chronically high blood pressure. "
            "Severity generally tracks how long and how severely blood pressure has been elevated. "
            "Many cases are first noticed during a routine eye exam, before other symptoms appear."
        ),
        "symptoms": [
            "Often no symptoms in early stages",
            "Blurred vision",
            "Headaches",
            "Double vision",
            "Reduced visual field in more severe cases",
        ],
    },
    "M": {
        "description": (
            "A very common refractive condition where the eye focuses light in front of the "
            "retina instead of directly on it, making distant objects appear blurry while close-up "
            "vision stays clear. It usually develops in childhood or adolescence and can progress "
            "with age."
        ),
        "symptoms": [
            "Blurry distance vision (e.g. trouble reading signs)",
            "Squinting to see clearly",
            "Eye strain or headaches",
            "Difficulty seeing while driving, especially at night",
        ],
    },
}

# Per-class identity colors used on the About page (badge, card accent, and the
# precision/recall scatter plot). A fixed-order categorical palette (never
# cycled), validated for CVD-safety and contrast with the dataviz skill's
# checker against this site's actual card surfaces -- not hand-picked.
CLASS_ACCENT_COLORS = {
    "A": ("#2a78d6", "#3987e5"),
    "C": ("#008300", "#008300"),
    "D": ("#e87ba4", "#d55181"),
    "G": ("#eda100", "#c98500"),
    "H": ("#1baf7a", "#199e70"),
    "M": ("#eb6834", "#d95926"),
    "N": ("#4a3aa7", "#9085e9"),
}

# Real per-class precision/recall/F1, sourced directly from each config's own
# classification report (not invented). Keyed by model registry key, then class
# code. Used for the "model reliability panel" shown with each prediction.
CLASS_METRICS = {
    "convnext_swint_01": {
        # fine_tuning_stage_1_tta_classification_report.txt
        "A": {"precision": 0.9880, "recall": 1.0000, "f1": 0.9939, "support": 82},
        "C": {"precision": 0.9937, "recall": 0.9814, "f1": 0.9875, "support": 161},
        "D": {"precision": 0.8933, "recall": 0.6570, "f1": 0.7571, "support": 446},
        "G": {"precision": 0.7500, "recall": 0.7592, "f1": 0.7546, "support": 245},
        "H": {"precision": 0.9318, "recall": 0.6508, "f1": 0.7664, "support": 63},
        "M": {"precision": 0.7236, "recall": 0.7479, "f1": 0.7355, "support": 119},
        "N": {"precision": 0.7187, "recall": 0.9270, "f1": 0.8097, "support": 452},
    },
    "convnext_vits16_03": {
        # fine_tuning_stage_2_tta_classification_report.txt
        "A": {"precision": 1.0000, "recall": 0.9634, "f1": 0.9814, "support": 82},
        "C": {"precision": 0.9875, "recall": 0.9814, "f1": 0.9844, "support": 161},
        "D": {"precision": 0.8321, "recall": 0.7668, "f1": 0.7981, "support": 446},
        "G": {"precision": 0.7860, "recall": 0.7796, "f1": 0.7828, "support": 245},
        "H": {"precision": 0.8913, "recall": 0.6508, "f1": 0.7523, "support": 63},
        "M": {"precision": 0.7818, "recall": 0.7227, "f1": 0.7511, "support": 119},
        "N": {"precision": 0.7553, "recall": 0.8673, "f1": 0.8074, "support": 452},
    },
}

# ----------------------------------------------------------------------------
# OOD gate
# ----------------------------------------------------------------------------
OOD_K_NEIGHBORS = 5  # must match what was used when the .npz was built

# ----------------------------------------------------------------------------
# session / security
# ----------------------------------------------------------------------------
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me-before-deploying")
SESSION_COOKIE_NAME = "session"

# ----------------------------------------------------------------------------
# admin -- accounts logging in with one of these emails get access to the
# in-browser database viewer at /admin/database. Not stored in the database
# itself deliberately -- see CLAUDE.md for the reasoning (survives database
# resets/copies without needing a re-migration step).
# ----------------------------------------------------------------------------
ADMIN_EMAILS = {"admin@gmail.com"}

# ----------------------------------------------------------------------------
# history page -- pagination
# ----------------------------------------------------------------------------
HISTORY_PAGE_SIZE = 20

# ----------------------------------------------------------------------------
# Google sign-in -- uses the Google Identity Services "Sign in with Google"
# button + server-side ID-token verification. Only the Client ID is needed
# here, not the secret -- Client IDs aren't sensitive (they're embedded in
# public page HTML on every site that uses this button); only a server-to-
# server OAuth code exchange would need the secret, which this flow doesn't do.
# ----------------------------------------------------------------------------
GOOGLE_CLIENT_ID = os.environ.get(
    "GOOGLE_CLIENT_ID",
    "45088332944-5tjhpo85rvsv0s9olrcpnpls5tissd8b.apps.googleusercontent.com",
)
GOOGLE_OAUTH_ENABLED = bool(GOOGLE_CLIENT_ID)
