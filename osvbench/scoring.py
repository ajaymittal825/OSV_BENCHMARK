"""Scores of the questioned signatures for the WD (B1, B2) and WI (B3, B4) baselines.

Every function returns {writer: (genuine scores, skilled-forgery scores, random-forgery scores)}.
The random-number calls are kept in a fixed order, so the same seed gives the same reference draws.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def split_writer(w, g, x, h=None):
    """Reference pool (first 14 genuine), genuine test (other 10) and skilled forgeries of writer x.

    With the file hashes h, the test set is de-duplicated: a test genuine signature that is an
    exact copy of an image in the reference pool, and repeated copies in the test set, are dropped.
    The reference pool, and therefore the random reference draws, stay the same."""
    gi = np.where((w == x) & (g == 1))[0]; fi = np.where((w == x) & (g == 0))[0]
    pool, gt = gi[:14], gi[14:]
    if h is not None:
        seen = set(h[pool]); keep = []
        for i in gt:
            if h[i] not in seen:
                keep.append(i); seen.add(h[i])
        gt = np.array(keep, dtype=int)
        seen = set(); keep = []
        for i in fi:
            if h[i] not in seen:
                keep.append(i); seen.add(h[i])
        fi = np.array(keep, dtype=int)
    return pool, gt, fi


def _dec(clf, A):
    return clf.decision_function(A) if len(A) else np.zeros(0)


def wd_scores(F, w, g, k, reps=5, seed=0, h=None):
    """Writer-dependent RBF SVM per writer: k references against two reference-pool genuine
    signatures from each of 30 other writers (random forgeries). Random-forgery test impostors:
    one test genuine from each of 20 further writers."""
    rng = np.random.default_rng(seed); ws = np.unique(w)
    out = {x: ([], [], []) for x in ws}; pools = {x: split_writer(w, g, x, h) for x in ws}
    for _ in range(reps):
        for x in ws:
            pool, gt, ft = pools[x]
            refs = rng.choice(pool, k, replace=False)
            others = rng.choice(ws[ws != x], min(30, len(ws) - 1), replace=False)
            neg = np.concatenate([rng.choice(pools[o][0], 2, replace=False) for o in others])
            rest = ws[~np.isin(ws, np.r_[others, x])]
            rf = np.concatenate([pools[o][1][:1] for o in rng.choice(rest, min(20, len(rest)), replace=False)])
            clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced").fit(
                np.r_[F[refs], F[neg]], np.r_[np.ones(k), np.zeros(len(neg))])
            out[x][0].append(_dec(clf, F[gt]))
            out[x][1].append(_dec(clf, F[ft]))
            out[x][2].append(_dec(clf, F[rf]))
    return {x: tuple(np.concatenate(v) for v in t) for x, t in out.items()}


def ref_scores(E, w, g, k, fn, reps=5, seed=0, h=None):
    """Writer-independent score: fn(questioned, reference) averaged over the k references."""
    rng = np.random.default_rng(seed); out = {}; ws = np.unique(w)
    for x in ws:
        pool, gt, ft = split_writer(w, g, x, h); G = []; Fo = []; R = []
        rest = ws[ws != x]
        for _ in range(reps):
            refs = rng.choice(pool, k, replace=False)
            rf = np.array([t[0] for t in (split_writer(w, g, o, h)[1] for o in rng.choice(rest, 20, replace=False))
                           if len(t)], dtype=int)
            for arr, idx in ((G, gt), (Fo, ft), (R, rf)):
                arr.append(np.mean([fn(E[idx], E[[ri]]) for ri in refs], 0) if len(idx) else np.zeros(0))
        out[x] = (np.concatenate(G), np.concatenate(Fo), np.concatenate(R))
    return out


def wi_model(Es, ws_, gs, seed=0, npairs=40):
    """Dichotomy model (B3): logistic regression on |f(q)-f(r)| of source-dataset pairs,
    genuine-genuine (1) against genuine-skilled (0)."""
    rng = np.random.default_rng(seed); A = []; Y = []
    for x in np.unique(ws_):
        gi = np.where((ws_ == x) & (gs == 1))[0]; fi = np.where((ws_ == x) & (gs == 0))[0]
        a = rng.choice(gi, npairs); b = rng.choice(gi, npairs); m = a != b
        A.append(np.abs(Es[a[m]] - Es[b[m]])); Y.append(np.ones(m.sum()))
        a = rng.choice(gi, npairs); c = rng.choice(fi, npairs)
        A.append(np.abs(Es[a] - Es[c])); Y.append(np.zeros(npairs))
    sc = StandardScaler().fit(np.concatenate(A))
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(np.concatenate(A)), np.concatenate(Y))
    return lambda P: clf.decision_function(sc.transform(P))


def cosine(Q, R):
    """Cosine similarity of L2-normalised embeddings (B4)."""
    return Q @ R.T[:, 0]
