import sys
import torch
import torch.nn.functional as F
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# detection: outputs cropped face at 160x160
mtcnn = MTCNN(image_size=160, margin=0)
# embedding: FaceNet pretrained on VGGFace2
model = InceptionResnetV1(pretrained="vggface2").eval()

def get_embedding(path):
    img = Image.open(path).convert("RGB")
    face = mtcnn(img)
    if face is None:
        print("No face detected in", path)
        return None
    with torch.no_grad():
        emb = model(face.unsqueeze(0))
    return F.normalize(emb, dim=1)   # normalize so cosine becomes dot product

paths = sys.argv[1:]
embs = [get_embedding(p) for p in paths]
print("Embedding shape:", embs[0].shape)

for i in range(len(paths)):
    for j in range(i + 1, len(paths)):
        sim = (embs[i] @ embs[j].T).item()
        print(f"{paths[i]}  vs  {paths[j]}  ->  similarity = {sim:.3f}")
