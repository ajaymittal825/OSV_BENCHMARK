"""EER, bootstrap intervals, held-out thresholds and the further analyses of Section VII-D."""

import numpy as np
from sklearn.metrics import roc_curve


def eer(y, s):
    """Equal error rate (%) and the threshold at which it is reached."""
    fpr, tpr, th = roc_curve(y, s); fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2 * 100, th[i]


def pool(S, ws, neg=1):
    """Pool scores of writers ws; neg=1 skilled forgeries, neg=2 random forgeries as impostors."""
    y = np.concatenate([np.r_[np.ones(len(S[x][0])), np.zeros(len(S[x][neg]))] for x in ws])
    s = np.concatenate([np.r_[S[x][0], S[x][neg]] for x in ws])
    return y, s


def summarize(S, n_boot=500, n_folds=5, extended=False):
    """EER_global with 95% bootstrap CI over writers, EER_user, and FRR/FAR at a global threshold
    fixed, for each of five writer folds, on the writers of the other four folds."""
    ws = np.array([x for x in sorted(S) if len(S[x][0]) and len(S[x][1])])  # writers with a test set
    y, s = pool(S, ws); eg, _ = eer(y, s)
    rng = np.random.default_rng(1)
    bs = [eer(*pool(S, rng.choice(ws, len(ws))))[0] for _ in range(n_boot)]
    eu = [eer(*pool(S, [x]))[0] for x in ws]
    folds = np.array_split(np.random.default_rng(2).permutation(ws), n_folds)
    FR = []; FA = []; acc_fix = []
    for k in range(n_folds):
        val = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        _, t = eer(*pool(S, val)); yt, st = pool(S, folds[k])
        fr = np.mean(st[yt == 1] < t); fa = np.mean(st[yt == 0] >= t)
        FR.append(fr * 100); FA.append(fa * 100); acc_fix.append((1 - (fr + fa) / 2) * 100)
    r = dict(EERg=eg, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), EERu=np.mean(eu),
             FRR=np.mean(FR), FAR=np.mean(FA), n_writers=len(ws))
    if extended:
        fpr, tpr, _ = roc_curve(y, s); bal = (tpr + 1 - fpr) / 2; ib = bal.argmax()
        er, _ = eer(*pool(S, ws, neg=2)); eu = np.array(eu)
        r.update(acc_testthr=bal.max() * 100, FAR_testthr=fpr[ib] * 100, FRR_testthr=(1 - tpr[ib]) * 100,
                 acc_fixed=np.mean(acc_fix), EER_random=er,
                 wr_eer0=np.mean(eu == 0) * 100, wr_eer30=np.mean(eu >= 30) * 100,
                 eu_med=np.median(eu), eu_q1=np.percentile(eu, 25), eu_q3=np.percentile(eu, 75))
    return r


def per_writer_eer(S):
    return [eer(*pool(S, [x]))[0] for x in sorted(S)]
