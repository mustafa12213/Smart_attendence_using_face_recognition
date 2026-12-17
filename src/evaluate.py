import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

def load(split):
    d = np.load(f"embeddings/{split}.npz")
    return d["embs"], d["labels"]

E, E_lab = load("enrolled")
K, K_lab = load("test_known")
U, _ = load("test_unknown")

# 1) prototype per student = mean of their embeddings (normalized)
names = np.array(sorted(set(E_lab)))
protos = []
for n in names:
    m = E[E_lab == n].mean(axis=0)
    protos.append(m / np.linalg.norm(m))
protos = np.array(protos)

# 2) For each image: highest similarity and its owner
def score(X):
    S = X @ protos.T
    return S.max(axis=1), names[S.argmax(axis=1)]

k_sim, k_pred = score(K)
u_sim, _ = score(U)
id_correct = (k_pred == K_lab)

print(f"Closed-set accuracy (no threshold): {id_correct.mean()*100:.2f}%")

# 3) Try thresholds from 0 to 1
rows = []
for t in np.linspace(0, 1, 501):
    dir_ = np.mean(id_correct & (k_sim >= t))   # correctly recognized
    far = np.mean(u_sim >= t)                   # unknown accepted
    rows.append((t, dir_, far, 1 - dir_))
df = pd.DataFrame(rows, columns=["threshold", "DIR", "FAR", "FRR"])
df.to_csv("results/threshold_sweep.csv", index=False)

# 4) EER
i = (df["FAR"] - df["FRR"]).abs().idxmin()
r = df.iloc[i]
print(f"EER ~ {(r.FAR + r.FRR) / 2 * 100:.2f}% at threshold = {r.threshold:.3f}")

print("\nthreshold |   DIR   |   FAR   |   FRR")
for t in [0.4, 0.5, 0.6, 0.7]:
    r = df.iloc[(df["threshold"] - t).abs().idxmin()]
    print(f"   {t:.2f}   | {r.DIR*100:6.2f}% | {r.FAR*100:6.2f}% | {r.FRR*100:6.2f}%")

# 5) Plot ROC
plt.figure(figsize=(5, 5))
plt.plot(df["FAR"], df["DIR"])
plt.xlabel("FAR")
plt.ylabel("DIR (correct identification rate)")
plt.title("ROC - FaceNet (VGGFace2) on LFW")
plt.grid(True)
plt.savefig("results/roc_facenet.png", dpi=200, bbox_inches="tight")
print("\nSaved: results/threshold_sweep.csv and results/roc_facenet.png")
