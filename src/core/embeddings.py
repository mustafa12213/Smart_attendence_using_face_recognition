"""
Embedding extraction for face recognition models.
Supports FaceNet (VGGFace2, CASIA-WebFace) and ArcFace (InsightFace).
"""
from enum import Enum
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
import cv2
from insightface.app import FaceAnalysis


class ModelType(Enum):
    """Supported face recognition models."""
    VGGFACE2 = "vggface2"
    CASIA_WEBFACE = "casia-webface"
    ARCFACE_BUFFALO_L = "buffalo_l"
    ARCFACE_BUFFALO_S = "buffalo_s"


class EmbeddingExtractor:
    """
    Unified interface for extracting face embeddings from different models.
    """

    def __init__(
        self,
        model_type: ModelType = ModelType.VGGFACE2,
        device: str = "cpu",
        det_size: Tuple[int, int] = (640, 640),
    ):
        self.model_type = model_type
        self.device = device
        self.det_size = det_size
        self._model = None
        self._detector = None
        self._init_model()

    def _init_model(self):
        """Initialize the model and detector based on model type."""
        if self.model_type in (ModelType.VGGFACE2, ModelType.CASIA_WEBFACE):
            # FaceNet with MTCNN
            self._detector = MTCNN(image_size=160, margin=0, device=self.device)
            self._model = InceptionResnetV1(pretrained=self.model_type.value).eval().to(self.device)
        else:
            # ArcFace with InsightFace
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
            self._model = FaceAnalysis(
                name=self.model_type.value,
                providers=providers,
                allowed_modules=["detection", "recognition"]
            )
            self._model.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=self.det_size)
            self._detector = None  # InsightFace has built-in detector

    def extract(self, image: np.ndarray | Image.Image | str | Path) -> Optional[np.ndarray]:
        """
        Extract normalized embedding from an image.

        Args:
            image: Image as numpy array, PIL Image, or file path

        Returns:
            Normalized embedding vector (512-dim for FaceNet, 512-dim for ArcFace) or None if no face detected
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert to PIL if numpy
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        if self.model_type in (ModelType.VGGFACE2, ModelType.CASIA_WEBFACE):
            return self._extract_facenet(image)
        else:
            return self._extract_arcface(image)

    def _extract_facenet(self, image: Image.Image) -> Optional[np.ndarray]:
        """Extract embedding using FaceNet (MTCNN + InceptionResnetV1)."""
        face = self._detector(image)
        if face is None:
            return None
        with torch.no_grad():
            emb = self._model(face.unsqueeze(0).to(self.device))
            emb = F.normalize(emb, dim=1)
        return emb.squeeze(0).cpu().numpy()

    def _extract_arcface(self, image: Image.Image) -> Optional[np.ndarray]:
        """Extract embedding using ArcFace (InsightFace)."""
        # Convert PIL to numpy for InsightFace
        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        faces = self._model.get(img_bgr)
        if not faces:
            return None

        # Take the largest face
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return face.normed_embedding  # Already normalized

    def extract_batch(self, images: List[np.ndarray | Image.Image | str | Path]) -> List[Optional[np.ndarray]]:
        """Extract embeddings from multiple images."""
        return [self.extract(img) for img in images]

    @property
    def embedding_dim(self) -> int:
        """Return embedding dimension for the current model."""
        return 512  # Both FaceNet and ArcFace produce 512-dim embeddings


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two normalized embeddings."""
    return float(np.dot(emb1, emb2))


def cosine_distance(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine distance (1 - similarity)."""
    return 1.0 - cosine_similarity(emb1, emb2)