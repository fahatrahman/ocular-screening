"""
Inference-time preprocessing. Every function body here is copied verbatim from
`Working files/Preprocessing codes/preprocessing_2.ipynb` -- the exact code that
produced the dataset every model was trained on. Do not hand-retype these; if the
source notebook ever changes, resync from there, not from memory.

After the cv2/numpy steps below, the training notebooks additionally apply
Resize((224,224)) -> ToTensor -> Normalize(ImageNet mean/std) -- that half lives in
`to_model_input()` at the bottom of this file.
"""
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from . import config


# ----------------------------------------------------------------------------
# verbatim from preprocessing_2.ipynb
# ----------------------------------------------------------------------------
def clahe_lab_l(img_rgb, clip_limit=1.5, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB), {
        "clahe_clip_limit": clip_limit,
        "clahe_tile_grid": f"{tile_grid_size[0]}x{tile_grid_size[1]}",
    }


def threshold_roi(img_rgb, tolerance=7, padding=0.03):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tolerance
    h, w = gray.shape

    if mask.sum() < 0.05 * mask.size:
        return img_rgb.copy(), {"roi_method": "threshold_fallback_original"}

    ys, xs = np.where(mask)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())

    pad_y = int((y2 - y1 + 1) * padding)
    pad_x = int((x2 - x1 + 1) * padding)

    y1 = max(0, y1 - pad_y)
    y2 = min(h - 1, y2 + pad_y)
    x1 = max(0, x1 - pad_x)
    x2 = min(w - 1, x2 + pad_x)

    return img_rgb[y1:y2 + 1, x1:x2 + 1].copy(), {
        "roi_method": "threshold",
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_x2": x2,
        "crop_y2": y2,
    }


def adaptive_gamma(img_rgb, target_mean=0.50, gamma_min=0.80, gamma_max=1.20):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v = hsv[:, :, 2].astype(np.float32) / 255.0
    mask = v > 0.05

    if mask.sum() < 0.05 * v.size:
        gamma = 1.0
    else:
        mean_v = float(np.clip(v[mask].mean(), 1e-4, 0.9999))
        gamma = float(np.log(target_mean) / np.log(mean_v))
        gamma = float(np.clip(gamma, gamma_min, gamma_max))

    hsv[:, :, 2] = np.clip(np.power(v, gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), {"gamma": gamma}


def median_filter(img_rgb, ksize=3):
    return cv2.medianBlur(img_rgb, ksize), {"median_ksize": ksize}


# ----------------------------------------------------------------------------
# variant-aware pipeline -- runs only the steps the active model was trained with
# ----------------------------------------------------------------------------
_STEP_FUNCS = {
    "clahe": clahe_lab_l,
    "roi": threshold_roi,
    "gamma": adaptive_gamma,
    "median": median_filter,
}


def run_preprocessing_pipeline(img_rgb: np.ndarray, steps: list[str]) -> tuple[np.ndarray, dict]:
    """Runs the cv2/numpy preprocessing steps in order, exactly matching how the
    dataset was built (each stage reads from the previous stage's output, not the
    original each time -- so this must stay sequential, not parallel)."""
    info = {}
    out = img_rgb
    for step_name in steps:
        out, step_info = _STEP_FUNCS[step_name](out)
        info[step_name] = step_info
    return out, info


# ----------------------------------------------------------------------------
# resize + tensor + normalize -- matches image_transform in every training notebook
# ----------------------------------------------------------------------------
_eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_image_rgb(file_bytes: bytes) -> np.ndarray:
    """Mirrors preprocessing_2.ipynb's read_image_rgb, adapted for an in-memory
    upload instead of a file path."""
    data = np.frombuffer(file_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image -- not a valid image file.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def to_model_input(img_rgb: np.ndarray) -> torch.Tensor:
    """Resize(224) + ToTensor + ImageNet normalize -> a [1, 3, 224, 224] batch."""
    pil_image = Image.fromarray(img_rgb)
    tensor = _eval_transform(pil_image)
    return tensor.unsqueeze(0)


def preprocess_upload(file_bytes: bytes) -> tuple[torch.Tensor, np.ndarray, dict]:
    """Full pipeline for one uploaded image, using the ACTIVE model's variant.
    Returns (model_input_tensor, preprocessed_rgb_uint8_for_display, step_info)."""
    active = config.get_active_model_config()
    img_rgb = load_image_rgb(file_bytes)
    processed_rgb, info = run_preprocessing_pipeline(img_rgb, active["preprocessing_steps"])
    tensor = to_model_input(processed_rgb)
    return tensor, processed_rgb, info
