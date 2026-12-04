"""How do models fail on cause combinations never seen in training? (uses the FSDD shards)

    python experiments/combo_diagnosis.py --out runs/fsdd > experiments/results/combo_diagnosis.txt
"""

import argparse

import numpy as np

from cpiv.attribution import CausalAttributor
from cpiv.benchmark import merge_datasets, select_mode, split_indices

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
a = p.parse_args()

rows: dict[str, list[tuple[float, float, float, float]]] = {"rf": [], "logreg": []}
for seed in a.seeds:
    d = merge_datasets([f"{a.out}/seed{seed}/shard{k}" for k in (0, 1)])
    X, names = select_mode(d, "paired")
    Y, sp = d["Y"], split_indices(d)
    tr, te = sp["train"], sp["test_combo"]
    for be in rows:
        att = CausalAttributor(backend=be, n_estimators=150, random_state=seed).fit(
            X[tr], Y[tr], names, X_val=X[sp["val"]])
        pred = (att.predict_proba(X[te]) >= 0.5).astype(int)
        npred, tp = pred.sum(1), (pred & Y[te]).sum(1)
        rows[be].append((npred.mean(), np.mean(tp >= 1), np.mean(tp == 2), np.mean(npred == 0)))
print("Unseen cause combinations (every test sample has exactly 2 true causes); mean over seeds:")
for be, r in rows.items():
    m = np.mean(r, axis=0)
    print(f"{be:7s} predicted causes/sample {m[0]:.2f} | at least one true cause found {m[1]:.2f} | "
          f"both found {m[2]:.2f} | nothing predicted {m[3]:.2f}   (seeds: {a.seeds})")
