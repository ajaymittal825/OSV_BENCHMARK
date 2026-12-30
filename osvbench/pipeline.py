"""Runs the four baselines under the cross-dataset protocol and the in-domain experiment."""

import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from . import BASELINES, DATASETS, SOURCE_OF
from .features import handcrafted_scaled
from .metrics import summarize
from .models import embed, load_net, siamese_finetune, train_cnn
from .scoring import cosine, ref_scores, wd_scores, wi_model


def get_models(data, weights_dir, mode="pretrained", epochs=10, siamese_epochs=4, verbose=True):
    """CNN (for B2, B3) and Siamese CNN (for B4) for each source dataset.

    mode="pretrained" loads the weights used in the paper; mode="train" trains them again
    (results then differ slightly from the paper, because training is not bit-for-bit repeatable).
    """
    models = {}
    for src in sorted(set(SOURCE_OF.values())):
        X, w, g = data[src]["X"], data[src]["w"], data[src]["g"]; nw = len(np.unique(w))
        if mode == "pretrained":
            cnn = load_net(os.path.join(weights_dir, f"cnn_{src}.pt"), nw)
            siam = load_net(os.path.join(weights_dir, f"siam_{src}.pt"), nw)
        else:
            if verbose: print(f"Training CNN on {src} ...", flush=True)
            cnn = train_cnn(X, w, g, epochs=epochs, seed=0, verbose=verbose)
            os.makedirs(weights_dir, exist_ok=True)
            torch.save(cnn.state_dict(), os.path.join(weights_dir, f"cnn_{src}.pt"))
            siam = load_net(os.path.join(weights_dir, f"cnn_{src}.pt"), nw)  # copy, then fine-tune
            if verbose: print(f"Siamese fine-tuning on {src} ...", flush=True)
            siam = siamese_finetune(siam, X, w, g, epochs=siamese_epochs, verbose=verbose)
            torch.save(siam.state_dict(), os.path.join(weights_dir, f"siam_{src}.pt"))
        models[src] = (cnn.eval(), siam.eval())
    return models


def baseline_scores(data, tg, models, k, dedup=False):
    """Scores of B1-B4 on test dataset tg with k references (dedup: drop exact duplicate test images)."""
    X, w, g = data[tg]["X"], data[tg]["w"], data[tg]["g"]; src = SOURCE_OF[tg]
    h = data[tg]["h"] if dedup else None
    cnn, siam = models[src]
    F = handcrafted_scaled(X)
    E = embed(cnn, X); Ez = StandardScaler().fit_transform(E)
    wim = wi_model(embed(cnn, data[src]["X"]), data[src]["w"], data[src]["g"], seed=0)
    Es = embed(siam, X); Es /= np.linalg.norm(Es, axis=1, keepdims=True)
    return {
        "B1": wd_scores(F, w, g, k, h=h),
        "B2": wd_scores(Ez, w, g, k, h=h),
        "B3": ref_scores(E, w, g, k, lambda Q, R: wim(np.abs(Q - R)), h=h),
        "B4": ref_scores(Es, w, g, k, cosine, h=h),
    }


def run_benchmark(data, models, ks=(1, 5, 10), datasets=DATASETS, verbose=True):
    """Returns (results table for all k, extended table for k=5, k=5 scores for the figures)."""
    rows, ext, scores5 = [], [], {}
    for tg in datasets:
        t = time.time()
        for k in ks:
            S = baseline_scores(data, tg, models, k)
            for b in BASELINES:
                r = summarize(S[b], extended=(k == 5))
                rows.append(dict(baseline=b, dataset=tg, k=k, **{a: r[a] for a in ("EERg", "lo", "hi", "EERu", "FRR", "FAR")}))
                if k == 5:
                    ext.append(dict(baseline=b, dataset=tg, **r)); scores5[(b, tg)] = S[b]
        if verbose: print(f"{tg}: done in {time.time() - t:.0f}s", flush=True)
    G = pd.DataFrame(rows).round(2).sort_values(["dataset", "baseline", "k"]).reset_index(drop=True)
    R = pd.DataFrame(ext).round(2).sort_values(["dataset", "baseline"]).reset_index(drop=True)
    return G, R, scores5


def run_dedup(data, models, datasets=("BHSig260-Bengali", "BHSig260-Hindi"), k=5, verbose=True):
    """k = 5 results with and without the exact duplicate test images (same reference draws)."""
    rows = []
    for tg in datasets:
        for dedup in (False, True):
            S = baseline_scores(data, tg, models, k, dedup=dedup)
            for b in BASELINES:
                r = summarize(S[b])
                n_gen = sum(len(v[0]) for v in S[b].values()) // 5
                rows.append(dict(dataset=tg, baseline=b, test_set="de-duplicated" if dedup else "as distributed",
                                 writers=r["n_writers"], test_genuine=n_gen,
                                 **{a: r[a] for a in ("EERg", "lo", "hi", "EERu")}))
        if verbose: print(f"{tg}: duplicate check done", flush=True)
    return pd.DataFrame(rows).round(2)


def run_domain(data, weights_dir, cross_model, mode="pretrained", epochs=10, verbose=True):
    """In-domain (112 Hindi writers) versus cross-dataset (Bengali) CNN on the same 48 Hindi writers."""
    X, w, g = data["BHSig260-Hindi"]["X"], data["BHSig260-Hindi"]["w"], data["BHSig260-Hindi"]["g"]
    rs = np.random.default_rng(7).permutation(np.unique(w)); trw, tew = rs[:112], rs[112:]
    mtr = np.isin(w, trw); mte = np.isin(w, tew)
    if mode == "pretrained":
        net_in = load_net(os.path.join(weights_dir, "cnn_hindi_in.pt"), 112)
    else:
        if verbose: print("Training in-domain CNN on 112 Hindi writers ...", flush=True)
        net_in = train_cnn(X[mtr], w[mtr], g[mtr], epochs=epochs, seed=0, verbose=verbose)
        torch.save(net_in.state_dict(), os.path.join(weights_dir, "cnn_hindi_in.pt"))
    B = data["BHSig260-Bengali"]
    rows = []
    for name, net, sX, sw, sg in [("in-domain (Hindi writers)", net_in, X[mtr], w[mtr], g[mtr]),
                                  ("cross-dataset (Bengali)", cross_model, B["X"], B["w"], B["g"])]:
        E = embed(net, X[mte]); wim = wi_model(embed(net, sX), sw, sg, seed=0)
        S2 = wd_scores(StandardScaler().fit_transform(E), w[mte], g[mte], 5)
        S3 = ref_scores(E, w[mte], g[mte], 5, lambda Q, R: wim(np.abs(Q - R)))
        for b, S in (("B2", S2), ("B3", S3)):
            r = summarize(S)
            rows.append(dict(training=name, baseline=b, **{a: r[a] for a in ("EERg", "lo", "hi", "EERu")}))
    return pd.DataFrame(rows).round(2)


def compare(new, expected, keys, cols, tol=0.10):
    """Table of new against expected values and the largest absolute difference per column."""
    m = new.merge(expected, on=keys, suffixes=("", "_paper"))
    out = m[keys].copy()
    for c in cols:
        out[c] = m[c]; out[c + "_paper"] = m[c + "_paper"]; out["d_" + c] = (m[c] - m[c + "_paper"]).round(2)
    worst = max(out["d_" + c].abs().max() for c in cols)
    return out, worst, worst <= tol
