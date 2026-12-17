"""
Smart Attendance - Core Face Recognition Engine
"""
from .recognizer import FaceRecognizer, RecognitionResult
from .embeddings import EmbeddingExtractor, ModelType

__all__ = [
    "FaceRecognizer",
    "RecognitionResult",
    "EmbeddingExtractor",
    "ModelType",
]