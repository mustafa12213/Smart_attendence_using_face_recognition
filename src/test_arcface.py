import sys
import cv2
from insightface.app import FaceAnalysis

# buffalo_l: has detector (SCRFD) + recognizer (ArcFace)
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640))   # ctx_id=-1 means CPU

def get_embedding(path):
    faces = app.get(cv2.imread(path))
    if not faces:
        print("No face detected in", path)
        return None
    # If more than one face, take the largest
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.normed_embedding   # ready normalized

paths = sys.argv[1:]
embs = [get_embedding(p) for p in paths]
print("Embedding shape:", embs[0].shape)
for i in range(len(paths)):
    for j in range(i + 1, len(paths)):
        print(f"{paths[i]}  vs  {paths[j]}  ->  similarity = {float(embs[i] @ embs[j]):.3f}")
