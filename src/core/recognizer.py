"""
Face Recognition Engine for Smart Attendance System.
Handles enrollment, identification, and verification with configurable thresholds.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any
import numpy as np
import json
import logging
from PIL import Image

from .embeddings import EmbeddingExtractor, ModelType, cosine_similarity

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Result of a face recognition attempt."""
    person_id: Optional[str] = None
    person_name: Optional[str] = None
    similarity: float = 0.0
    is_recognized: bool = False
    is_unknown: bool = True
    threshold_used: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "person_name": self.person_name,
            "similarity": round(self.similarity, 4),
            "is_recognized": self.is_recognized,
            "is_unknown": self.is_unknown,
            "threshold_used": round(self.threshold_used, 4),
        }


@dataclass
class EnrolledPerson:
    """Represents an enrolled person with their embeddings."""
    person_id: str
    name: str
    embeddings: List[np.ndarray] = field(default_factory=list)
    prototype: Optional[np.ndarray] = None

    def add_embedding(self, embedding: np.ndarray):
        """Add embedding and update prototype."""
        self.embeddings.append(embedding)
        self._update_prototype()

    def _update_prototype(self):
        """Compute prototype as mean of normalized embeddings."""
        if self.embeddings:
            stacked = np.stack(self.embeddings)
            mean_emb = stacked.mean(axis=0)
            self.prototype = mean_emb / np.linalg.norm(mean_emb)


class FaceRecognizer:
    """
    Main face recognition engine.

    Features:
    - Enrollment with multiple images per person
    - Identification (1:N) with configurable threshold
    - Verification (1:1) with configurable threshold
    - Prototype-based matching (mean of enrollments)
    - Persistence to disk
    """

    def __init__(
        self,
        model_type: ModelType = ModelType.VGGFACE2,
        device: str = "cpu",
        identification_threshold: float = 0.65,
        verification_threshold: float = 0.70,
        det_size: Tuple[int, int] = (640, 640),
    ):
        self.extractor = EmbeddingExtractor(model_type, device, det_size)
        self.identification_threshold = identification_threshold
        self.verification_threshold = verification_threshold
        self.enrolled_people: Dict[str, EnrolledPerson] = {}
        self._person_id_to_name: Dict[str, str] = {}

    def enroll(
        self,
        person_id: str,
        name: str,
        images: List[np.ndarray | Image.Image | str | Path] = None,
        embeddings: List[np.ndarray] = None,
    ) -> int:
        """
        Enroll a person with multiple images or pre-computed embeddings.

        Args:
            person_id: Unique identifier for the person
            name: Display name
            images: List of images (arrays, PIL Images, or paths)
            embeddings: List of pre-computed embeddings (alternative to images)

        Returns:
            Number of successfully enrolled items
        """
        if images is None and embeddings is None:
            raise ValueError("Either images or embeddings must be provided")
        if images is not None and embeddings is not None:
            raise ValueError("Provide either images or embeddings, not both")
        if person_id not in self.enrolled_people:
            self.enrolled_people[person_id] = EnrolledPerson(person_id=person_id, name=name)
            self._person_id_to_name[person_id] = name

        person = self.enrolled_people[person_id]
        success_count = 0

        if images is not None:
            for img in images:
                emb = self.extractor.extract(img)
                if emb is not None:
                    person.add_embedding(emb)
                    success_count += 1
                else:
                    logger.warning(f"Failed to extract face from image for {name}")
            logger.info(f"Enrolled {name} ({person_id}): {success_count}/{len(images)} images")
        else:
            for emb in embeddings:
                person.add_embedding(emb)
                success_count += 1
            logger.info(f"Enrolled {name} ({person_id}): {success_count} embeddings")

        return success_count

    def enroll_from_directory(self, person_id: str, name: str, directory: Path, extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> int:
        """Enroll person from a directory of images."""
        images = []
        for ext in extensions:
            images.extend(sorted(directory.glob(f"*{ext}")))
        return self.enroll(person_id, name, images)

    def identify(self, image: np.ndarray | Image.Image | str | Path, threshold: Optional[float] = None) -> RecognitionResult:
        """
        Identify a face (1:N matching against all enrolled people).

        Args:
            image: Input image
            threshold: Override default identification threshold

        Returns:
            RecognitionResult with best match or unknown
        """
        threshold = threshold or self.identification_threshold
        emb = self.extractor.extract(image)

        if emb is None:
            return RecognitionResult(
                is_recognized=False,
                is_unknown=True,
                threshold_used=threshold,
            )

        if not self.enrolled_people:
            return RecognitionResult(
                similarity=0.0,
                is_recognized=False,
                is_unknown=True,
                threshold_used=threshold,
            )

        # Compute similarities against all prototypes
        best_similarity = -1.0
        best_person_id = None

        for person_id, person in self.enrolled_people.items():
            if person.prototype is not None:
                sim = cosine_similarity(emb, person.prototype)
                if sim > best_similarity:
                    best_similarity = sim
                    best_person_id = person_id

        is_recognized = best_similarity >= threshold

        return RecognitionResult(
            person_id=best_person_id if is_recognized else None,
            person_name=self._person_id_to_name.get(best_person_id) if is_recognized else None,
            similarity=best_similarity,
            is_recognized=is_recognized,
            is_unknown=not is_recognized,
            threshold_used=threshold,
        )

    def verify(
        self,
        person_id: str,
        image: np.ndarray | Image.Image | str | Path,
        threshold: Optional[float] = None,
    ) -> RecognitionResult:
        """
        Verify a face against a specific enrolled person (1:1 matching).

        Args:
            person_id: ID of the person to verify against
            image: Input image
            threshold: Override default verification threshold

        Returns:
            RecognitionResult
        """
        threshold = threshold or self.verification_threshold

        if person_id not in self.enrolled_people:
            return RecognitionResult(
                person_id=person_id,
                person_name=self._person_id_to_name.get(person_id),
                similarity=0.0,
                is_recognized=False,
                is_unknown=True,
                threshold_used=threshold,
            )

        emb = self.extractor.extract(image)
        if emb is None:
            return RecognitionResult(
                person_id=person_id,
                person_name=self._person_id_to_name.get(person_id),
                similarity=0.0,
                is_recognized=False,
                is_unknown=True,
                threshold_used=threshold,
            )

        person = self.enrolled_people[person_id]
        if person.prototype is None:
            return RecognitionResult(
                person_id=person_id,
                person_name=person.name,
                similarity=0.0,
                is_recognized=False,
                is_unknown=True,
                threshold_used=threshold,
            )

        similarity = cosine_similarity(emb, person.prototype)
        is_recognized = similarity >= threshold

        return RecognitionResult(
            person_id=person_id if is_recognized else None,
            person_name=person.name if is_recognized else None,
            similarity=similarity,
            is_recognized=is_recognized,
            is_unknown=not is_recognized,
            threshold_used=threshold,
        )

    def get_enrolled_list(self) -> List[Dict[str, Any]]:
        """Get list of all enrolled people."""
        return [
            {
                "person_id": p.person_id,
                "name": p.name,
                "num_embeddings": len(p.embeddings),
                "has_prototype": p.prototype is not None,
            }
            for p in self.enrolled_people.values()
        ]

    def remove_person(self, person_id: str) -> bool:
        """Remove an enrolled person."""
        if person_id in self.enrolled_people:
            del self.enrolled_people[person_id]
            del self._person_id_to_name[person_id]
            return True
        return False

    def clear(self):
        """Clear all enrolled people."""
        self.enrolled_people.clear()
        self._person_id_to_name.clear()

    def save(self, path: Path):
        """Save enrolled people to disk."""
        data = {}
        for person_id, person in self.enrolled_people.items():
            data[person_id] = {
                "name": person.name,
                "embeddings": [e.tolist() for e in person.embeddings],
            }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved {len(data)} enrolled people to {path}")

    def load(self, path: Path) -> int:
        """Load enrolled people from disk."""
        if not path.exists():
            logger.warning(f"Enrollment file not found: {path}")
            return 0

        with open(path, "r") as f:
            data = json.load(f)

        self.clear()
        for person_id, person_data in data.items():
            person = EnrolledPerson(person_id=person_id, name=person_data["name"])
            for emb_list in person_data["embeddings"]:
                person.add_embedding(np.array(emb_list, dtype=np.float32))
            self.enrolled_people[person_id] = person
            self._person_id_to_name[person_id] = person_data["name"]

        logger.info(f"Loaded {len(self.enrolled_people)} enrolled people from {path}")
        return len(self.enrolled_people)

    def set_thresholds(self, identification: Optional[float] = None, verification: Optional[float] = None):
        """Update recognition thresholds."""
        if identification is not None:
            self.identification_threshold = identification
        if verification is not None:
            self.verification_threshold = verification

    @property
    def num_enrolled(self) -> int:
        return len(self.enrolled_people)