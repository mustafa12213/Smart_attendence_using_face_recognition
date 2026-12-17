import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.datasets import fetch_lfw_people

SEED = 42            # Fixed seed so the split is the same every time (important for the paper)
N_ENROLLED = 100     # Number of enrolled students
N_ENROLL_IMGS = 5    # Enrollment images per student

# 1) Load LFW (people with 10+ images)
lfw = fetch_lfw_people(min_faces_per_person=10, color=True, resize=1.0,
                       slice_=None, data_home="data/raw")
X, y, names = lfw.images, lfw.target, lfw.target_names
if X.max() <= 1.0:
    X = X * 255.0
X = X.astype(np.uint8)

# 2) Randomly choose who is enrolled and who is unknown
rng = np.random.default_rng(SEED)
people = rng.permutation(len(names))
enrolled_ids, unknown_ids = people[:N_ENROLLED], people[N_ENROLLED:]

def save(img, folder, name, i):
    d = Path("data") / folder / name.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(d / f"{i}.jpg")

counts = {"enrolled": 0, "test_known": 0, "test_unknown": 0}

# 3) Enrolled: first 5 images for enrollment, rest for testing
for pid in enrolled_ids:
    idx = rng.permutation(np.where(y == pid)[0])
    for k, j in enumerate(idx):
        folder = "enrolled" if k < N_ENROLL_IMGS else "test_known"
        save(X[j], folder, names[pid], k)
        counts[folder] += 1

# 4) Unknown: all their images for testing
for pid in unknown_ids:
    for k, j in enumerate(np.where(y == pid)[0]):
        save(X[j], "test_unknown", names[pid], k)
        counts["test_unknown"] += 1

print("Enrolled people:", len(enrolled_ids), "| Unknown people:", len(unknown_ids))
print("Images:", counts)
