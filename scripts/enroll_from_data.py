#!/usr/bin/env python
"""
Enroll persons from the data/enrolled directory into the database and recognizer.
"""
import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.recognizer import FaceRecognizer, ModelType
from src.core.embeddings import EmbeddingExtractor
from src.database.session import init_db, get_session
from src.database.repository import PersonRepository, EnrollmentRepository


def enroll_all(model_type: ModelType = ModelType.VGGFACE2):
    """Enroll all persons from data/enrolled directory."""
    # Initialize database
    project_root = Path(__file__).parent.parent
    db_path = project_root / "data" / "attendance.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    init_db(f"sqlite:///{db_path}")

    # Initialize recognizer and extractor
    recognizer = FaceRecognizer(model_type=model_type)
    extractor = EmbeddingExtractor(model_type=model_type)

    enrolled_dir = project_root / "data" / "enrolled"
    if not enrolled_dir.exists():
        print(f"Enrollment directory not found: {enrolled_dir}")
        return

    with get_session() as session:
        for person_dir in sorted(enrolled_dir.iterdir()):
            if not person_dir.is_dir():
                continue

            person_id = person_dir.name
            name = person_dir.name.replace("_", " ")

            # Get or create person in database
            person = PersonRepository.get_by_id(session, person_id)
            if not person:
                person = PersonRepository.create(session, person_id, name)
                print(f"Created person in DB: {name}")

            # Collect images
            images = []
            for ext in (".jpg", ".jpeg", ".png"):
                images.extend(sorted(person_dir.glob(f"*{ext}")))

            if not images:
                print(f"No images found for {name}")
                continue

            # Extract embeddings
            embeddings = []
            for img_path in images:
                emb = extractor.extract(img_path)
                if emb is not None:
                    embeddings.append(emb)

            if not embeddings:
                print(f"No faces detected for {name}")
                continue

            # Save to database
            for i, emb in enumerate(embeddings):
                EnrollmentRepository.add_image(
                    session,
                    person_id,
                    f"enrolled/{person_id}/{images[i].name}",
                    emb.tolist(),
                    model_type.value,
                    is_primary=(i == 0),
                )

            # Enroll in recognizer
            recognizer.enroll(person_id, name, embeddings=embeddings)

            print(f"Enrolled {name}: {len(embeddings)} embeddings from {len(images)} images")

    # Save recognizer state
    recognizer.save(project_root / "data" / "enrollments.json")
    print("\nAll enrollments saved!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vggface2", choices=["vggface2", "casia-webface", "buffalo_l"])
    args = parser.parse_args()

    model_type = ModelType(args.model)
    enroll_all(model_type)