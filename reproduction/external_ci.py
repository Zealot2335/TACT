"""Trial-level bootstrap intervals for the ARQ-CRISP validation (Table 5).

2,000 resamples with replacement of the 30 held-out episodes in each fold.
Predictions stay fixed (no retraining), folds are averaged equally, and the
same resample weights are used for every model so contrasts are paired.
Run after external.py; writes ext_boot_*.npz and external_ci.csv.
"""
import csv

import numpy as np

B = 2000
SEED = 20261219
FOLDS = {"pose": ["Pose1", "Pose2", "Pose3"],
         "object": ["SpoolSolder", "brush", "screwDriver"]}
MODELS = ("clock", "tactile", "both", "indexed")


def pred(split, k, model):
    if model == "tactile":
        return np.load("ext_%s_%s.npy" % (split, k)).astype(np.float64)
    return np.load("ext_%s_%s_%s.npy" % (model, split, k)).astype(np.float64)


def pair_matrix(s, yy, ee, n):
    """M[i,j] = sum of h(s_p, s_n) over positive frames of i, negative of j."""
    M = np.zeros((n, n))
    npos = np.zeros(n)
    nneg = np.zeros(n)
    for i in range(n):
        p = np.sort(s[(ee == i) & yy])
        npos[i] = len(p)
        for j in range(n):
            ng = s[(ee == j) & ~yy]
            nneg[j] = len(ng)
            if len(p) == 0 or len(ng) == 0:
                continue
            ng = np.sort(ng)
            lo = np.searchsorted(ng, p, "left")
            hi = np.searchsorted(ng, p, "right")
            M[i, j] = np.sum(lo + 0.5 * (hi - lo))
    return M, npos, nneg


def main():
    m = np.load("ext_meta.npz")
    y = m["y"].astype(bool)
    ep = m["episode"]
    rng = np.random.default_rng(SEED)
    rows = []
    for split in ("pose", "object"):
        groups = m["pose"] if split == "pose" else m["obj"]
        boot = {model: [] for model in MODELS}
        for k in FOLDS[split]:
            sel = groups == k
            ee0 = ep[sel]
            uniq = np.unique(ee0)
            ee = np.searchsorted(uniq, ee0)
            n = len(uniq)
            W = rng.multinomial(n, np.ones(n) / n, B)
            fold = {}
            for model in MODELS:
                s = pred(split, k, model)
                M, npos, nneg = pair_matrix(s, y[sel], ee, n)
                fold[model] = np.einsum("bi,ij,bj->b", W, M, W) / (W @ npos) / (W @ nneg)
                boot[model].append(fold[model])
            np.savez("ext_boot_%s_%s.npz" % (split, k), **fold)
        avg = {k: np.mean(v, axis=0) for k, v in boot.items()}
        for name, a in list(avg.items()) + [
                ("both-tactile", avg["both"] - avg["tactile"]),
                ("both-clock", avg["both"] - avg["clock"]),
                ("indexed-tactile", avg["indexed"] - avg["tactile"]), ("indexed-clock", avg["indexed"] - avg["clock"]), ("both-indexed", avg["both"] - avg["indexed"]), ("clock-tactile", avg["clock"] - avg["tactile"])]:
            lo, hi = np.percentile(a, [2.5, 97.5])
            metric = "auc" if name in MODELS else "auc_diff"
            rows.append([split, name, metric, a.mean(), lo, hi])
    with open("external_ci.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "model", "metric", "bootstrap_mean", "lo", "hi"])
        w.writerows(rows)
    for r in rows:
        print("%-6s %-13s %8.3f  [%7.3f, %7.3f]" % (r[0], r[1], r[3], r[4], r[5]))


if __name__ == "__main__":
    main()

