import sys
import numpy as np
import pandas as pd

MODEL = sys.argv[1]

def load(split):
    d = np.load(f"embeddings_{MODEL}/{split}.npz")
    return d["embs"], d["labels"]

E, E_lab = load("enrolled")
K, K_lab = load("test_known")
U, U_lab = load("test_unknown")

names = np.array(sorted(set(E_lab)))
protos = []
for n in names:
    m = E[E_lab == n].mean(axis=0)
    protos.append(m / np.linalg.norm(m))
protos = np.array(protos)

def score(X):
    S = X @ protos.T
    return S.max(axis=1), names[S.argmax(axis=1)]

k_sim, k_pred = score(K)
u_sim, _ = score(U)
k_ok = (k_pred == K_lab)

rng = np.random.default_rng(42)
k_val = rng.random(len(K)) < 0.5
people = np.array(sorted(set(U_lab)))
rng.shuffle(people)
val_people = set(people[: len(people) // 2])
u_val = np.array([l in val_people for l in U_lab])

def rates(t, ksim, kok, usim):
    return np.mean(kok & (ksim >= t)), np.mean(usim >= t)

ts = np.linspace(0, 1, 1001)
val = np.array([rates(t, k_sim[k_val], k_ok[k_val], u_sim[u_val]) for t in ts])
far_v, frr_v = val[:, 1], 1 - val[:, 0]
t_eer = ts[np.argmin(np.abs(far_v - frr_v))]
t_far1 = ts[np.argmax(far_v <= 0.01)]

print(f"Model: {MODEL}")
print(f"Closed-set accuracy (test): {k_ok[~k_val].mean()*100:.2f}%\n")
rows = []
for label, t in [("EER point", t_eer), ("FAR<=1% point", t_far1)]:
    d, f = rates(t, k_sim[~k_val], k_ok[~k_val], u_sim[~u_val])
    rows.append({"model": MODEL, "operating_point": label, "threshold": round(t, 3),
                 "DIR_%": round(d * 100, 2), "FAR_%": round(f * 100, 2),
                 "FRR_%": round((1 - d) * 100, 2)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(f"results/final_{MODEL}.csv", index=False)
