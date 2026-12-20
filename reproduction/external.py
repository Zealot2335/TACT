"""Independent validation on ARQ-CRISP slip_detection_dataset_2021 (uSkin, 90 grasps).

Usage:
  python external.py                 # evaluate saved group-heldout predictions
  python external.py --refit --data-dir ../crisp/data
"""
import argparse
import csv
import glob
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SENSOR_KEYS = ("GGCNN2",)


def load_dataset(data_dir):
    import h5py

    frames, labels, objs, poses, eps, idxs, lens = [], [], [], [], [], [], []
    for fi, fname in enumerate(sorted(glob.glob(str(Path(data_dir) / "*.h5")))):
        h = h5py.File(fname, "r")

        def leaves(g, path=()):
            if isinstance(g, h5py.Group) and "tactile_slips_label" in g:
                yield path, g
            elif isinstance(g, h5py.Group):
                for key in g:
                    yield from leaves(g[key], path + (key,))

        file_leaves = list(leaves(h))
        for j, (path, exp) in enumerate(file_leaves):
            lab = exp["tactile_slips_label"][()].astype(int)
            raw = exp["tactile_data_raw"][()].transpose(2, 0, 1).reshape(len(lab), -1).astype(np.float32)
            n = len(lab)
            keep = np.isin(lab, [0,1,4,5]) & (np.arange(n) >= 19)
            b = np.median(raw[:min(20, n)], axis=0)
            d = raw - b
            d1 = raw - np.r_[raw[:1], raw[:-1]]
            d5 = raw - np.r_[np.repeat(raw[:1], 5, axis=0), raw[:-5]]
            frames.append(np.c_[d[keep], d1[keep], d5[keep]])
            labels.append(np.isin(lab, [1, 5]).astype(np.int8)[keep])
            objs.append(np.repeat(path[1], n)[keep])
            poses.append(np.repeat(path[2], n)[keep])
            eps.append(np.repeat(len(eps), n)[keep])
            idxs.append(np.arange(n, dtype=np.int32)[keep])
            lens.append(np.repeat(n, n)[keep])
    meta = dict(y=np.concatenate(labels), obj=np.concatenate(objs), pose=np.concatenate(poses),
                episode=np.concatenate(eps), index=np.concatenate(idxs), length=np.concatenate(lens))
    return np.concatenate(frames).astype(np.float32), meta


def refit(data_dir):
    F, m = load_dataset(data_dir)
    np.savez_compressed("ext_meta.npz", **m)
    T = m["index"].astype(np.float32); L = m["length"].astype(np.float32); Y = m["y"]
    for scheme, keys in (("pose", m["pose"]), ("object", m["obj"])):
        for k in np.unique(keys):
            te = keys == k; tr = ~te
            cases = {"clock": T[:, None], "tactile": F, "both": np.c_[F, T, T / L], "indexed": np.c_[F,T]}
            def fit_case(item):
                name,X=item
                clf = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=31, random_state=17)
                clf.fit(X[tr], Y[tr])
                p = clf.predict_proba(X[te])[:, 1].astype("f")
                np.save(f"ext_{scheme}_{k}.npy" if name == "tactile" else f"ext_{name}_{scheme}_{k}.npy", p)
                print(scheme, k, name, round(roc_auc_score(Y[te], p), 4), flush=True)


            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(fit_case,cases.items()))
def matched(y, s, t, sel):
    yy = y[sel].astype(bool); ss = s[sel]; tt = t[sel]
    order = np.argsort(tt, kind="stable"); yy = yy[order]; ss = ss[order]; tt = tt[order]
    starts = np.r_[0, np.flatnonzero(np.diff(tt)) + 1]; ends = np.r_[starts[1:], len(tt)]
    num = 0.0; den = 0
    for a, b in zip(starts, ends):
        pos = np.sort(ss[a:b][yy[a:b]]); neg = np.sort(ss[a:b][~yy[a:b]])
        if len(pos) == 0 or len(neg) == 0: continue
        lo = np.searchsorted(neg, pos, "left"); hi = np.searchsorted(neg, pos, "right")
        num += np.sum(lo + 0.5 * (hi - lo)); den += len(pos) * len(neg)
    return num / den


def exp_auc(y, s, t, sel):
    yy = y[sel].astype(bool); ss = s[sel]; tt = t[sel]
    r = rankdata(ss); cnt = np.bincount(tt); m = np.divide(np.bincount(tt, weights=r), cnt, out=np.zeros(len(cnt)), where=cnt > 0)
    n = yy.sum(); return (np.sum(m[tt[yy]]) - n * (n + 1) / 2) / (n * (len(yy) - n))


def evaluate():
    m = np.load("ext_meta.npz"); y = m["y"]; t = m["index"]
    rows = []
    for scheme, groups in (("pose", m["pose"]), ("object", m["obj"])):
        for model in ("clock", "tactile", "both", "indexed"):
            p = np.zeros(len(y), dtype=np.float32)
            for k in np.unique(groups):
                sel = groups == k
                q = np.load(f"ext_{scheme}_{k}.npy") if model == "tactile" else np.load(f"ext_{model}_{scheme}_{k}.npy")
                assert len(q) == sel.sum(); p[sel] = q
            aucs, css, shs = [], [], []
            for k in np.unique(groups):
                sel = groups == k
                aucs.append(float(roc_auc_score(y[sel], p[sel])))
                css.append(float(matched(y, p, t, sel))); shs.append(float(exp_auc(y, p, t, sel)))
            rows.append([scheme, model, np.mean(aucs), np.mean(shs), np.mean(css),
                         "/".join(f"{x:.3f}" for x in aucs), "/".join(f"{x:.3f}" for x in css)])
            print(scheme, model, "AUC %.3f Shuffle %.3f C %.3f" % tuple(np.mean([aucs, shs, css], 1)))
    with open("external_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "model", "auc", "shuffle", "concordance", "fold_aucs", "fold_concordance"]); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--refit", action="store_true"); ap.add_argument("--data-dir", default="../crisp/data"); a = ap.parse_args()
    refit(a.data_dir) if a.refit else evaluate()



