"""
Unit tests for core face recognition functionality.
"""
import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.embeddings import (
    EmbeddingExtractor,
    ModelType,
    cosine_similarity,
    cosine_distance,
)
from src.core.recognizer import FaceRecognizer, RecognitionResult, EnrolledPerson


class TestEmbeddings:
    """Test embedding extraction and similarity functions."""

    def test_cosine_similarity_identical(self):
        """Test cosine similarity of identical vectors."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([1.0, 0.0, 0.0])
        assert cosine_similarity(a, b) == 1.0

    def test_cosine_similarity_orthogonal(self):
        """Test cosine similarity of orthogonal vectors."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([0.0, 1.0, 0.0])
        assert cosine_similarity(a, b) == 0.0

    def test_cosine_similarity_opposite(self):
        """Test cosine similarity of opposite vectors."""
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([-1.0, 0.0, 0.0])
        assert cosine_similarity(a, b) == -1.0

    def test_cosine_distance(self):
        """Test cosine distance is 1 - similarity."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        sim = cosine_similarity(a, b)
        dist = cosine_distance(a, b)
        assert dist == 1.0 - sim

    def test_model_types(self):
        """Test all model types are defined."""
        assert ModelType.VGGFACE2.value == "vggface2"
        assert ModelType.CASIA_WEBFACE.value == "casia-webface"
        assert ModelType.ARCFACE_BUFFALO_L.value == "buffalo_l"
        assert ModelType.ARCFACE_BUFFALO_S.value == "buffalo_s"


class TestRecognizer:
    """Test face recognizer functionality."""

    def setup_method(self):
        """Create a recognizer with dummy embeddings for testing."""
        self.recognizer = FaceRecognizer(
            model_type=ModelType.VGGFACE2,
            identification_threshold=0.6,
            verification_threshold=0.7,
        )
        # Create dummy embeddings for testing
        self.emb1 = np.array([1.0] + [0.0] * 511, dtype=np.float32)
        self.emb1 = self.emb1 / np.linalg.norm(self.emb1)
        self.emb2 = np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)
        self.emb2 = self.emb2 / np.linalg.norm(self.emb2)

    def test_enroll_and_identify(self):
        """Test enrolling and identifying a person."""
        person_id = "test_001"
        name = "Test Person"

        # Enroll with one embedding
        count = self.recognizer.enroll(person_id, name, embeddings=[self.emb1])
        assert count == 1
        assert self.recognizer.num_enrolled == 1

        # Identify with same embedding (should match)
        # Note: We can't easily test identify() without a real image,
        # but we can test the internal prototype computation
        person = self.recognizer.enrolled_people[person_id]
        assert person.prototype is not None
        assert np.allclose(person.prototype, self.emb1)

    def test_enroll_multiple_images(self):
        """Test enrolling multiple images creates prototype."""
        person_id = "test_002"
        name = "Test Person 2"

        count = self.recognizer.enroll(person_id, name, embeddings=[self.emb1, self.emb2])
        assert count == 2

        person = self.recognizer.enrolled_people[person_id]
        assert len(person.embeddings) == 2
        # Prototype should be normalized mean
        expected_proto = (self.emb1 + self.emb2) / 2
        expected_proto = expected_proto / np.linalg.norm(expected_proto)
        assert np.allclose(person.prototype, expected_proto)

    def test_recognition_result(self):
        """Test RecognitionResult dataclass."""
        result = RecognitionResult(
            person_id="test_001",
            person_name="Test Person",
            similarity=0.85,
            is_recognized=True,
            is_unknown=False,
            threshold_used=0.65,
        )
        d = result.to_dict()
        assert d["person_id"] == "test_001"
        assert d["similarity"] == 0.85
        assert d["is_recognized"] is True

    def test_unknown_result(self):
        """Test unknown recognition result."""
        result = RecognitionResult(
            similarity=0.3,
            is_recognized=False,
            is_unknown=True,
            threshold_used=0.65,
        )
        assert result.person_id is None
        assert result.person_name is None
        assert result.is_recognized is False
        assert result.is_unknown is True

    def test_clear(self):
        """Test clearing all enrollments."""
        self.recognizer.enroll("test_001", "Test", embeddings=[self.emb1])
        assert self.recognizer.num_enrolled == 1
        self.recognizer.clear()
        assert self.recognizer.num_enrolled == 0

    def test_remove_person(self):
        """Test removing a specific person."""
        self.recognizer.enroll("test_001", "Test 1", embeddings=[self.emb1])
        self.recognizer.enroll("test_002", "Test 2", embeddings=[self.emb2])
        assert self.recognizer.num_enrolled == 2

        removed = self.recognizer.remove_person("test_001")
        assert removed is True
        assert self.recognizer.num_enrolled == 1
        assert "test_001" not in self.recognizer.enrolled_people

        # Try removing non-existent
        removed = self.recognizer.remove_person("non_existent")
        assert removed is False

    def test_set_thresholds(self):
        """Test updating thresholds."""
        self.recognizer.set_thresholds(identification=0.8, verification=0.85)
        assert self.recognizer.identification_threshold == 0.8
        assert self.recognizer.verification_threshold == 0.85

        # Partial update
        self.recognizer.set_thresholds(identification=0.7)
        assert self.recognizer.identification_threshold == 0.7
        assert self.recognizer.verification_threshold == 0.85


class TestEnrolledPerson:
    """Test EnrolledPerson functionality."""

    def test_add_embedding(self):
        """Test adding embeddings updates prototype."""
        person = EnrolledPerson(person_id="test", name="Test")
        emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        person.add_embedding(emb)
        assert len(person.embeddings) == 1
        assert np.allclose(person.prototype, emb)

        # Add second embedding
        emb2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        person.add_embedding(emb2)
        assert len(person.embeddings) == 2

        # Prototype should be mean
        expected = (emb + emb2) / 2
        expected = expected / np.linalg.norm(expected)
        assert np.allclose(person.prototype, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])