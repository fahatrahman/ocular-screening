"""
The inference engine: loads the ACTIVE model (config.py) once at process startup,
and exposes a single predict() function the web routes call per upload.

Everything here mirrors code already verified in the training notebooks:
- forward pass / softmax -> class probabilities (same pattern as every eval cell)
- Grad-CAM via pytorch-grad-cam, same FusionLogitsWrapper trick used in every
  notebook's Grad-CAM cells (the model returns (logits, fused, alpha); grad-cam
  needs a module that returns just logits)
- OOD gate: k-NN distance of the new image's fused vector against the saved
  reference pool, compared to the calibrated threshold -- see website_plan.md
  section 5c for the full reasoning.
"""
import io
import base64
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from sklearn.neighbors import NearestNeighbors

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from . import config, preprocessing, shape_gate
from .ml_model import build_model_for_registry_entry

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# class order is always alphabetical (A, C, D, G, H, M, N) -- but we read it back
# from each checkpoint at load time rather than hardcoding it, exactly so a future
# retrain/rescan can never silently desync the mapping from what's actually deployed.


class FusionLogitsWrapper(nn.Module):
    """pytorch-grad-cam expects a module returning a single logits tensor; our
    model returns (logits, fused, alpha). Same wrapper used in every notebook."""
    def __init__(self, fusion_model):
        super().__init__()
        self.model = fusion_model

    def forward(self, x):
        logits, fused, alpha = self.model(x)
        return logits


@dataclass
class PredictionResult:
    predicted_class: str
    predicted_class_full_name: str
    confidence: float
    class_probabilities: dict          # {class_code: probability}
    class_metrics: dict                # this model's real measured precision/recall/f1 for the predicted class
    is_low_confidence: bool
    is_likely_non_fundus: bool
    ood_score: float
    ood_threshold: float
    gradcam_image_b64: str             # base64 PNG, ready to embed in an <img> tag
    model_key: str
    model_label: str


# confidence below this -> "uncertain result" banner (see website_plan.md 5c-i item 8)
LOW_CONFIDENCE_THRESHOLD = 0.60


def _ensure_checkpoint_file(path: Path) -> None:
    """Downloads a missing checkpoint/OOD-reference file from the public HF
    model repo before InferenceEngine tries to load it -- see config.py's
    CHECKPOINTS_REPO_ID comment for why this is needed on ephemeral hosts."""
    if path.exists():
        return
    url = f"https://huggingface.co/{config.CHECKPOINTS_REPO_ID}/resolve/main/{path.name}"
    print(f"Checkpoint file missing locally, downloading: {path.name}")
    response = requests.get(url, stream=True, timeout=300)
    response.raise_for_status()
    tmp_path = path.with_suffix(path.suffix + ".part")
    with open(tmp_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
    tmp_path.rename(path)
    print(f"Downloaded {path.name} ({path.stat().st_size / 1e6:.0f} MB)")


class InferenceEngine:
    """Loads exactly once (at import / app startup), reused for every request."""

    def __init__(self):
        self.model_cfg = config.get_active_model_config()

        _ensure_checkpoint_file(self.model_cfg["checkpoint_path"])
        _ensure_checkpoint_file(self.model_cfg["ood_reference_path"])

        if not self.model_cfg["checkpoint_path"].exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.model_cfg['checkpoint_path']}. "
                f"Place the .pth for '{self.model_cfg['key']}' in data/checkpoints/ "
                f"(see README.md)."
            )
        if not self.model_cfg["ood_reference_path"].exists():
            raise FileNotFoundError(
                f"OOD reference not found: {self.model_cfg['ood_reference_path']}. "
                f"Place the matching .npz in data/checkpoints/ (see README.md)."
            )

        checkpoint = torch.load(self.model_cfg["checkpoint_path"], map_location=DEVICE, weights_only=False)
        self.class_names = checkpoint["class_names"]
        self.class_to_idx = checkpoint["class_to_idx"]

        self.model = build_model_for_registry_entry(self.model_cfg, num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(DEVICE)
        self.model.eval()

        self.cam_model = FusionLogitsWrapper(self.model).to(DEVICE)
        self.cam_model.eval()
        self._gradcam = GradCAM(model=self.cam_model, target_layers=[self.model.gradcam_target_layer()])

        ood = np.load(self.model_cfg["ood_reference_path"])
        self.ood_threshold = float(ood["threshold"])
        self.ood_k = int(ood["k_neighbors"])
        self._nn_index = NearestNeighbors(n_neighbors=self.ood_k, metric="euclidean")
        self._nn_index.fit(ood["reference_features"])

        self.class_metrics = config.CLASS_METRICS.get(self.model_cfg["key"], {})

    @torch.no_grad()
    def _forward(self, tensor: torch.Tensor):
        tensor = tensor.to(DEVICE)
        logits, fused, alpha = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        return logits, fused[0], probs

    def _ood_score(self, fused_vec: torch.Tensor) -> float:
        vec = fused_vec.detach().cpu().numpy().reshape(1, -1)
        distances, _ = self._nn_index.kneighbors(vec)
        return float(distances.mean())

    def _make_gradcam_overlay(self, tensor: torch.Tensor, display_rgb: np.ndarray, predicted_idx: int) -> str:
        input_tensor = tensor.to(DEVICE)
        input_tensor.requires_grad_(True)
        targets = [ClassifierOutputTarget(predicted_idx)]

        with torch.enable_grad():
            grayscale_cam = self._gradcam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0]

        # display_rgb is already the preprocessed image at its native size; resize
        # to 224x224 to match what the model actually saw (same convention as the
        # notebooks' Grad-CAM cells).
        resized = np.array(Image.fromarray(display_rgb).resize((224, 224)))
        rgb_float = resized.astype(np.float32) / 255.0
        gradcam_image = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

        buf = io.BytesIO()
        Image.fromarray(gradcam_image).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def predict(self, file_bytes: bytes) -> PredictionResult:
        # Shape/color sanity check runs on the RAW image, independent of the
        # neural network -- see shape_gate.py for why this is a second,
        # separate signal rather than a variation on the k-NN gate below.
        raw_rgb = preprocessing.load_image_rgb(file_bytes)
        shape_result = shape_gate.check_fundus_shape(raw_rgb)

        tensor, display_rgb, _preprocess_info = preprocessing.preprocess_upload(file_bytes)

        logits, fused_vec, probs = self._forward(tensor)
        predicted_idx = int(torch.argmax(probs).item())
        predicted_class = self.class_names[predicted_idx]
        confidence = float(probs[predicted_idx].item())

        class_probabilities = {
            self.class_names[i]: float(probs[i].item()) for i in range(len(self.class_names))
        }

        ood_score = self._ood_score(fused_vec)
        # Flagged as non-fundus if EITHER independent gate fires -- the k-NN
        # gate (what the network "sees" internally) or the shape/color gate
        # (what the raw pixels physically look like).
        is_likely_non_fundus = (ood_score > self.ood_threshold) or shape_result["is_shape_suspicious"]

        gradcam_b64 = self._make_gradcam_overlay(tensor, display_rgb, predicted_idx)

        return PredictionResult(
            predicted_class=predicted_class,
            predicted_class_full_name=config.CLASS_FULL_NAMES.get(predicted_class, predicted_class),
            confidence=confidence,
            class_probabilities=class_probabilities,
            class_metrics=self.class_metrics.get(predicted_class, {}),
            is_low_confidence=confidence < LOW_CONFIDENCE_THRESHOLD,
            is_likely_non_fundus=is_likely_non_fundus,
            ood_score=ood_score,
            ood_threshold=self.ood_threshold,
            gradcam_image_b64=gradcam_b64,
            model_key=self.model_cfg["key"],
            model_label=self.model_cfg["label"],
        )


# module-level singleton -- imported once by main.py at app startup, reused for
# every request (loading the model per-request would be far too slow)
_engine: InferenceEngine | None = None


def get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine()
    return _engine
