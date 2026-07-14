import cv2
import numpy as np
from PIL import Image
from app.ml.model import get_model

# Load model once at startup
_model = get_model()


def detect_craters(image_path: str) -> list[dict]:
    """
    Load an image, preprocess it, run model inference,
    and return a list of detected crater dicts.
    """
    # Try cv2 first; fall back to PIL for formats cv2 may not handle on Windows
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        # PIL fallback (handles .tif, .img, etc.)
        try:
            pil_img = Image.open(image_path).convert("L")
            img = np.array(pil_img)
        except Exception as exc:
            raise ValueError(f"Cannot read image '{image_path}': {exc}")

    orig_h, orig_w = img.shape

    # ── Preprocess ────────────────────────────────────────────────────────────
    resized    = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    # Shape: (1, 224, 224, 1)
    tensor = normalized[np.newaxis, :, :, np.newaxis]

    # ── Inference ─────────────────────────────────────────────────────────────
    pred_mask = _model.predict(tensor)[0, :, :, 0]          # (224, 224)

    # ── Postprocess ───────────────────────────────────────────────────────────
    binary = (pred_mask > 0.5).astype(np.uint8) * 255

    # Morphological cleanup to remove small noise blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    scale_x = orig_w / 224.0
    scale_y = orig_h / 224.0

    craters: list[dict] = []
    for cnt in contours:
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < 5:          # ignore tiny noise
            continue
        craters.append({
            "x":      int(cx * scale_x),
            "y":      int(cy * scale_y),
            "radius": int(radius * max(scale_x, scale_y)),
        })

    return craters
