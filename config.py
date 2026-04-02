import os

"""
Central configuration file for paths and parameters.
All project-wide constants should be defined here.
"""

# -----------------------------
# Project Root
# -----------------------------
ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

# -----------------------------
# Paths
# -----------------------------
VIDEO_PATH = os.path.join(ROOT_DIR, "videos", "input_video.mp4")
OUTPUT_PATH = os.path.join(ROOT_DIR, "outputs", "tracked_video.avi")
YOLO_WEIGHTS = os.path.join(ROOT_DIR, "models", "yolo", "yolov8n.pt")
TARGET_PATH = os.path.join(ROOT_DIR, "TARGET")

# -----------------------------
# Detection Parameters
# -----------------------------
DETECT_CONF = 0.4        # YOLO detection confidence threshold
FRAME_INTERVAL = 5       # Run detection every N frames

# -----------------------------
# Face Recognition Parameters
# -----------------------------
FACE_THRESHOLD = 0.74    # Similarity threshold for face matching
MODEL_NAME = "ArcFace"   # DeepFace model
DETECTOR_BACKEND = "retinaface"  # Face detector backend

# -----------------------------
# Validation (Optional but important)
# -----------------------------
def validate_paths() -> None:
    """
    Check if required paths exist.
    """
    paths = {
        "VIDEO_PATH": VIDEO_PATH,
        "YOLO_WEIGHTS": YOLO_WEIGHTS,
        "TARGET_PATH": TARGET_PATH,
    }

    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"[WARNING] {name} does not exist: {path}")


# Run validation automatically when imported (optional)
validate_paths()