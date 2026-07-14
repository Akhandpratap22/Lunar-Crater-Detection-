import os
import numpy as np

# ── Optional TensorFlow support ──────────────────────────────────────────────
try:
    from tensorflow.keras.models import load_model as tf_load_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


class MockModel:
    """
    Lightweight fallback model — runs with pure NumPy/OpenCV.
    Generates a realistic multi-crater mask for demonstration purposes.
    """
    def predict(self, x):
        batch_size, h, w, _ = x.shape
        mask = np.zeros((batch_size, h, w, 1), dtype=np.float32)

        # Place 3 synthetic craters at different positions
        crater_defs = [
            (w // 2,  h // 2,  w // 6),   # centre
            (w // 4,  h // 4,  w // 10),  # top-left
            (3*w//4, 3*h//4,  w // 8),   # bottom-right
        ]
        for cx, cy, r in crater_defs:
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            mask[0, dist <= r, 0] = 1.0

        return mask


def get_model(model_path: str = "app/ml/weights/crater_unet.h5"):
    if TF_AVAILABLE and os.path.exists(model_path):
        try:
            print(f"[model] Loading weights from {model_path}")
            return tf_load_model(model_path)
        except Exception as exc:
            print(f"[model] Failed to load weights ({exc}), using MockModel.")
    else:
        reason = "TensorFlow not installed" if not TF_AVAILABLE else f"weights not found at {model_path}"
        print(f"[model] Using MockModel ({reason}).")
    return MockModel()
