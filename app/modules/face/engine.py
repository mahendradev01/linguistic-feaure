from __future__ import annotations

import numpy as np

from app.core.domain.entities import BoundingBox, FaceDetectionResult, FaceEmbeddingResult, FaceQualityResult, QualityGrade
from app.shared.constants import QUALITY_THRESHOLDS


class FaceDetectionEngine:
    """Module 1: Face detection (InsightFace RetinaFace or OpenCV fallback)."""

    def __init__(self, detector: str = "insightface") -> None:
        self.detector = detector
        self._insight_app = None

    def _get_insightface(self):
        if self._insight_app is not None:
            return self._insight_app
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=(640, 640))
            self._insight_app = app
            return app
        except Exception:
            return None

    def detect(self, image_bgr: np.ndarray) -> FaceDetectionResult:
        warnings: list[str] = []
        app = self._get_insightface() if self.detector == "insightface" else None

        if app is not None:
            faces = app.get(image_bgr)
            boxes: list[BoundingBox] = []
            for face in faces:
                bbox = face.bbox.astype(float).tolist()
                boxes.append(
                    BoundingBox(
                        x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3],
                        confidence=float(face.det_score),
                    )
                )
            if len(boxes) > 1:
                warnings.append("Multiple faces detected; using highest-confidence face.")
            if not boxes:
                return FaceDetectionResult(
                    face_count=0, usable=False, warnings=["No face detected."],
                    detector="insightface", detector_version="buffalo_l",
                )
            primary = max(boxes, key=lambda b: b.confidence)
            if primary.confidence < 0.5:
                warnings.append("Low-confidence face detection.")
            return FaceDetectionResult(
                face_count=len(boxes), primary_face=primary, all_faces=boxes,
                warnings=warnings, usable=True,
                detector="insightface", detector_version="buffalo_l",
            )

        from app.modules.face.onnx_engine import OnnxFaceEngine

        if OnnxFaceEngine.is_available():
            onnx = OnnxFaceEngine()
            primary = onnx.detect_primary_face(image_bgr)
            if primary:
                warnings.append("Using ONNX Runtime face pipeline (no compiler required).")
                return FaceDetectionResult(
                    face_count=1, primary_face=primary, all_faces=[primary],
                    warnings=warnings, usable=True,
                    detector="onnxruntime", detector_version="buffalo_l",
                )

        return self._detect_opencv(image_bgr)

    def _detect_opencv(self, image_bgr: np.ndarray) -> FaceDetectionResult:
        import cv2

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        boxes: list[BoundingBox] = []
        for x, y, w, h in faces:
            boxes.append(BoundingBox(x1=float(x), y1=float(y), x2=float(x + w), y2=float(y + h), confidence=0.6))
        if not boxes:
            return FaceDetectionResult(
                face_count=0, usable=False, warnings=["No face detected (OpenCV fallback)."],
                detector="opencv", detector_version="haarcascade",
            )
        primary = max(boxes, key=lambda b: (b.x2 - b.x1) * (b.y2 - b.y1))
        warnings = ["Using OpenCV Haar fallback; install insightface for production accuracy."]
        if len(boxes) > 1:
            warnings.append("Multiple faces detected.")
        return FaceDetectionResult(
            face_count=len(boxes), primary_face=primary, all_faces=boxes,
            warnings=warnings, usable=True, detector="opencv", detector_version="haarcascade",
        )


class FaceQualityEngine:
    """Module 2: Face quality analysis."""

    def analyze(self, image_bgr: np.ndarray, bbox: BoundingBox) -> FaceQualityResult:
        import cv2

        h, w = image_bgr.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return FaceQualityResult(
                grade=QualityGrade.POOR, score=0.0, resolution_score=0, brightness_score=0,
                blur_score=0, pose_score=0, visibility_score=0, recommend_recapture=True,
            )

        face_w, face_h = crop.shape[1], crop.shape[0]
        resolution_score = min(1.0, (face_w * face_h) / (112 * 112))

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray)) / 255.0
        brightness_score = 1.0 - abs(brightness - 0.5) * 2

        blur_score = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 200.0)

        aspect = face_w / max(face_h, 1)
        pose_score = 1.0 - min(1.0, abs(aspect - 0.85) * 2)
        visibility_score = min(1.0, bbox.confidence)

        score = (
            resolution_score * 0.25 + brightness_score * 0.15 + blur_score * 0.25
            + pose_score * 0.15 + visibility_score * 0.20
        )
        grade = self._grade(score)
        return FaceQualityResult(
            grade=grade, score=round(score, 4),
            resolution_score=round(resolution_score, 4),
            brightness_score=round(brightness_score, 4),
            blur_score=round(blur_score, 4),
            pose_score=round(pose_score, 4),
            visibility_score=round(visibility_score, 4),
            recommend_recapture=grade in {QualityGrade.POOR, QualityGrade.FAIR} and blur_score < 0.3,
            details={"face_width": face_w, "face_height": face_h},
        )

    @staticmethod
    def _grade(score: float) -> QualityGrade:
        if score >= QUALITY_THRESHOLDS["excellent"]:
            return QualityGrade.EXCELLENT
        if score >= QUALITY_THRESHOLDS["good"]:
            return QualityGrade.GOOD
        if score >= QUALITY_THRESHOLDS["fair"]:
            return QualityGrade.FAIR
        return QualityGrade.POOR

    @staticmethod
    def meets_minimum(quality: FaceQualityResult, minimum: str) -> bool:
        from app.core.domain.entities import QUALITY_ORDER
        min_grade = QualityGrade(minimum)
        return QUALITY_ORDER.index(quality.grade) >= QUALITY_ORDER.index(min_grade)


class FaceEmbeddingEngine:
    """Module 3: ArcFace 512-d embedding via InsightFace."""

    def __init__(self, model_version: str = "buffalo_l", embedding_version: str = "arcface-v1") -> None:
        self.model_version = model_version
        self.embedding_version = embedding_version
        self._detector = FaceDetectionEngine("insightface")

    def embed(self, image_bgr: np.ndarray, bbox: BoundingBox) -> FaceEmbeddingResult | None:
        import cv2

        from app.shared.utils import new_search_id

        app = self._detector._get_insightface()
        if app is not None:
            faces = app.get(image_bgr)
            if not faces:
                return None
            face = max(faces, key=lambda f: float(f.det_score))
            emb = face.normed_embedding.tolist()
            return FaceEmbeddingResult(
                embedding_id=new_search_id(),
                embedding=emb,
                embedding_version=self.embedding_version,
                model_version=self.model_version,
                confidence=float(face.det_score),
                dimension=len(emb),
            )

        from app.modules.face.onnx_engine import OnnxFaceEngine

        if OnnxFaceEngine.is_available():
            try:
                return OnnxFaceEngine().embed(image_bgr, bbox)
            except Exception:
                pass

        # Last resort: histogram embedding (low accuracy)
        h, w = image_bgr.shape[:2]
        x1, y1 = max(0, int(bbox.x1)), max(0, int(bbox.y1))
        x2, y2 = min(w, int(bbox.x2)), min(h, int(bbox.y2))
        crop = cv2.resize(image_bgr[y1:y2, x1:x2], (64, 64))
        vec = crop.astype(float).flatten()
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        # Pad/truncate to 512
        if len(vec) < 512:
            vec = np.pad(vec, (0, 512 - len(vec)))
        else:
            vec = vec[:512]
        emb = (vec / (np.linalg.norm(vec) + 1e-9)).tolist()
        return FaceEmbeddingResult(
            embedding_id=new_search_id(),
            embedding=emb,
            embedding_version="histogram-fallback-v1",
            model_version="opencv-fallback",
            confidence=0.4,
            dimension=512,
        )
