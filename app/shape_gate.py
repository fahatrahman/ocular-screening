"""
A second, independent non-fundus detector. Pure image-processing (no neural
network involved) -- checks whether the RAW uploaded image even has the
physical composition of a retinal fundus photo: a strongly-colored,
roughly circular/oval bright region that does not fill the entire frame
edge-to-edge, in the orange/red hue family fundus photos are known to have.

This is deliberately independent from the feature-space k-NN gate in
inference.py. That gate asks "does the neural network's internal
representation of this image look like a fundus photo." This one asks
"do the raw pixels even have the right shape and color to be one." A miss on
one doesn't imply a miss on the other -- see CLAUDE.md "Non-fundus detection"
for why the two together give better coverage than either alone.

Calibration: the bounds below are not guessed. They come from actually
measuring these five properties on 175 real images sampled across all 7
classes of the real training dataset (Working files/dataset/), then padding
each observed min/max slightly for headroom on data outside that sample.
Verified against real uploads already in this app's history: catches the
known-bad ones (a rectangular full-frame dog photo, several desaturated/
grayscale test images) with zero false positives on the genuine fundus test
uploads in the same history.
"""
import cv2
import numpy as np

# (low, high) -- a measurement outside this range counts as one "violation."
_BOUNDS = {
    "fill_ratio":   (0.40, 0.92),   # fraction of the frame that's non-near-black
    "aspect_ratio": (1.00, 1.55),   # bounding-box aspect ratio of the bright region
    "circularity":  (0.15, 0.95),   # 1.0 = perfect circle (isoperimetric compactness)
    "mean_hue":     (5.0, 40.0),    # OpenCV hue (0-179 scale); fundus photos are orange/red
    "mean_sat":     (55.0, 250.0),  # saturation; fundus photos are strongly colored, not washed out
}

# Flag as "doesn't look like a fundus photo" only if at least this many of the
# 5 signals are simultaneously out of range -- requiring more than one avoids
# a single borderline metric (e.g. slightly unusual lighting on a genuine
# photo) triggering a false alarm by itself.
_VIOLATIONS_TO_FLAG = 2

# A measurement this far outside its bound isn't a "borderline single metric"
# (the scenario _VIOLATIONS_TO_FLAG=2 guards against) -- it's a severe,
# standalone failure, and flags on its own even if nothing else is out of
# range. Currently only defined for circularity: a real non-fundus upload
# (a photo with a subject holding a gun) measured circularity 0.02 -- more
# than 7x below the 0.15 floor -- while every other one of its 5 signals
# happened to fall inside the normal fundus range, so it had only 1 total
# violation and slipped through undetected by the shape gate (it was still
# being caught by the separate OOD gate at the time). Verified against the
# full real scan history in this app's database before adding: this rule
# doesn't newly flag any of the previously-passing genuine scans.
_SEVERE_BOUNDS = {
    "circularity": (0.06, None),
}


def _measure(img_rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > 7
    fill_ratio = float(mask.sum()) / mask.size

    if mask.sum() < 10:
        # Almost entirely near-black -- can't measure shape/color meaningfully;
        # report worst-case values so this still gets flagged.
        return {"fill_ratio": fill_ratio, "aspect_ratio": 0.0, "circularity": 0.0,
                "mean_hue": 0.0, "mean_sat": 0.0}

    ys, xs = np.where(mask)
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    bw, bh = (x2 - x1 + 1), (y2 - y1 + 1)
    aspect_ratio = max(bw, bh) / max(min(bw, bh), 1)

    mask_u8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        if perim > 0:
            circularity = float(4 * np.pi * area / (perim * perim))

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0][mask]
    sat = hsv[:, :, 1][mask]

    return {
        "fill_ratio": fill_ratio,
        "aspect_ratio": float(aspect_ratio),
        "circularity": circularity,
        "mean_hue": float(hue.mean()) if hue.size else 0.0,
        "mean_sat": float(sat.mean()) if sat.size else 0.0,
    }


def check_fundus_shape(img_rgb: np.ndarray) -> dict:
    """img_rgb should be the RAW uploaded image (before any CLAHE/ROI/gamma/
    median preprocessing) -- that's what the calibration was measured against.
    Returns {"is_shape_suspicious": bool, "violations": [...], "measurements": {...}}."""
    measurements = _measure(img_rgb)
    violations = [key for key, (low, high) in _BOUNDS.items()
                  if measurements[key] < low or measurements[key] > high]
    severe = any(
        (low is not None and measurements[key] < low) or (high is not None and measurements[key] > high)
        for key, (low, high) in _SEVERE_BOUNDS.items()
    )
    return {
        "is_shape_suspicious": len(violations) >= _VIOLATIONS_TO_FLAG or severe,
        "violations": violations,
        "measurements": measurements,
    }
