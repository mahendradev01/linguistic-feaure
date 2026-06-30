"""Face detection + ArcFace embedding via ONNX Runtime (no InsightFace compile)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np
import requests

from app.config.settings import get_settings
from app.core.domain.entities import BoundingBox, FaceEmbeddingResult
from app.shared.utils import new_search_id

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)


class OnnxFaceEngine:
    """Runs det_10g.onnx + w600k_r50.onnx from InsightFace model zoo."""

    def __init__(self) -> None:
        settings = get_settings()
        self.model_dir = settings.data_dir / "models"
        self._rec_session = None

    def _ensure_models(self) -> None:
        rec = self.model_dir / "w600k_r50.onnx"
        if rec.exists():
            return
        self.model_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.model_dir / "buffalo_l.zip"
        if not zip_path.exists():
            resp = requests.get(BUFFALO_L_URL, timeout=120, stream=True)
            resp.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(self.model_dir)
        if not rec.exists():
            raise FileNotFoundError(f"Expected {rec} after extracting buffalo_l.zip")

    def _sessions(self):
        if self._rec_session is None:
            import onnxruntime as ort

            self._ensure_models()
            providers = ["CPUExecutionProvider"]
            self._rec_session = ort.InferenceSession(
                str(self.model_dir / "w600k_r50.onnx"), providers=providers
            )
        return self._rec_session

    def detect_primary_face(self, image_bgr: np.ndarray) -> BoundingBox | None:
        # Use OpenCV for bbox; ONNX recognition model handles embeddings.
        return self._opencv_fallback(image_bgr)

    def embed(self, image_bgr: np.ndarray, bbox: BoundingBox) -> FaceEmbeddingResult:
        rec_sess = self._sessions()
        h, w = image_bgr.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        face = image_bgr[y1:y2, x1:x2]
        if face.size == 0:
            raise ValueError("Empty face crop")
        face = cv2.resize(face, (112, 112))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB).astype(np.float32)
        face = (face - 127.5) / 127.5
        face = np.transpose(face, (2, 0, 1))[np.newaxis, ...]
        emb = rec_sess.run(None, {rec_sess.get_inputs()[0].name: face})[0][0]
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        return FaceEmbeddingResult(
            embedding_id=new_search_id(),
            embedding=emb.tolist(),
            embedding_version="arcface-onnx-buffalo_l",
            model_version="w600k_r50.onnx",
            confidence=bbox.confidence,
            dimension=len(emb),
        )

    @staticmethod
    def _opencv_fallback(image_bgr: np.ndarray) -> BoundingBox | None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return BoundingBox(x1=float(x), y1=float(y), x2=float(x + fw), y2=float(y + fh), confidence=0.55)

    @staticmethod
    def is_available() -> bool:
        try:
            import onnxruntime  # noqa: F401

            return True
        except ImportError:
            return False
