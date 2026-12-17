import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from facenet_pytorch import MTCNN, InceptionResnetV1

MODEL = sys.argv[1]   # vggface2 or casia-webface
mtcnn = MTCNN(image_size=160, margin=0)
model = InceptionResnetV1(pretrained=MODEL).eval()

out = Path(f"embeddings_{MODEL}")
out.mkdir(exist_ok=True)

for split in ["enrolled", "test_known", "test_unknown"]:
    paths = sorted(Path("data", split).glob("*/*.jpg"))
    embs, labels, kept, failed = [], [], [], 0
    for p in tqdm(paths, desc=split):
        face = mtcnn(Image.open(p).convert("RGB"))
        if face is None:
            failed += 1
            continue
        with torch.no_grad():
            e = F.normalize(model(face.unsqueeze(0)), dim=1)
        embs.append(e.squeeze(0).numpy())
        labels.append(p.parent.name)
        kept.append(str(p))
    np.savez(out / f"{split}.npz", embs=np.array(embs),
             labels=np.array(labels), paths=np.array(kept))
    print(f"{split}: total={len(paths)} | detected={len(kept)} | failed={failed}")
