"""MediaPipe Pose Landmarker wrapper with verified model download."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

MODEL_SPECS = {
    "lite": {
        "filename": "pose_landmarker_lite.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    },
    "full": {
        "filename": "pose_landmarker_full.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "sha256": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    },
    "heavy": {
        "filename": "pose_landmarker_heavy.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "sha256": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(variant: str = "full", model_path: Optional[str] = None,
                 download: bool = True) -> Path:
    if variant not in MODEL_SPECS:
        raise ValueError(f"variant must be one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[variant]
    path = Path(model_path) if model_path else Path("models") / spec["filename"]
    expected = spec["sha256"] if path.name == spec["filename"] else None
    if path.exists():
        if expected and sha256_file(path) != expected:
            raise RuntimeError(f"Model checksum mismatch: {path}. Delete it and retry.")
        return path
    if not download:
        raise FileNotFoundError(f"Model not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"[AI-Physio] Downloading {variant} pose model to {path} ...")
    urllib.request.urlretrieve(spec["url"], temporary)
    if expected and sha256_file(temporary) != expected:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Downloaded model failed SHA-256 verification")
    os.replace(temporary, path)
    return path


class PoseDetector:
    """Detect one pose; input frames are OpenCV BGR, converted to RGB."""

    def __init__(self, model_path: Optional[str] = None, variant: str = "full",
                 download_model: bool = True, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.model_path = ensure_model(variant, model_path, download_model)
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            output_segmentation_masks=False,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.results = None
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        # MediaPipe expects RGB; OpenCV capture/display frames are BGR.
        frame_rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        self.results = self.detector.detect_for_video(image, timestamp_ms)
        return self.results

    def get_landmarks(self, frame: np.ndarray) -> List[Dict[str, float]]:
        """Normalized landmarks plus pixel coordinates and visibility."""
        if not self.results or not self.results.pose_landmarks:
            return []
        height, width = frame.shape[:2]
        world = []
        if getattr(self.results, "pose_world_landmarks", None):
            world = self.results.pose_world_landmarks[0]
        landmarks: List[Dict[str, float]] = []
        for index, lm in enumerate(self.results.pose_landmarks[0]):
            item = {
                "id": float(index), "x": float(lm.x), "y": float(lm.y),
                "z": float(getattr(lm, "z", 0.0)),
                "pixel_x": float(lm.x * width), "pixel_y": float(lm.y * height),
                "visibility": float(getattr(lm, "visibility", 1.0) or 0.0),
                "presence": float(getattr(lm, "presence", 1.0) or 0.0),
            }
            if index < len(world):
                item.update({"world_x": float(world[index].x),
                             "world_y": float(world[index].y),
                             "world_z": float(world[index].z)})
            landmarks.append(item)
        return landmarks

    def close(self) -> None:
        if getattr(self, "detector", None) is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
