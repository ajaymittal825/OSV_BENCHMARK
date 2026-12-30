"""Meta-analysis (Section VI) and benchmark (Section VII) of the OSV survey.

    python run_benchmark.py --data-root /path/to/datasets --out results

By default the CNN weights in weights/ are used. With --mode train the CNNs are
trained again. With --compare the results are also compared with expected/.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from osvbench import DATASETS  # noqa: E402
from osvbench.data import duplicate_report, load_all  # noqa: E402
from osvbench.meta import check_against_paper, load_meta, meta_statistics  # noqa: E402
from osvbench.pipeline import compare, get_models, run_benchmark, run_dedup, run_domain  # noqa: E402
from osvbench import plots  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="folder that contains CEDAR, BHSig260-Bengali and BHSig260-Hindi")
    ap.add_argument("--out", default="results", help="output folder for tables and figures")
    ap.add_argument("--mode", choices=["pretrained", "train"], default="pretrained")
    ap.add_argument("--weights", default=None, help="weights folder (default: weights/ for pretrained, <out>/weights for train)")
    ap.add_argument("--cache", default=None, help="folder to cache the preprocessed images (default: <out>/cache)")
    ap.add_argument("--epochs", type=int, default=10, help="CNN epochs in --mode train")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads (the paper used 2)")
    ap.add_argument("--skip-domain", action="store_true", help="skip the in-domain experiment (Table VIII)")
    ap.add_argument("--compare", action="store_true", help="compare the results with the values in expected/")
    a = ap.parse_args(argv)

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    fig_dir = os.path.join(a.out, "figures"); os.makedirs(fig_dir, exist_ok=True)
    weights = a.weights or (os.path.join(HERE, "weights") if a.mode == "pretrained" else os.path.join(a.out, "weights"))
    cache = a.cache or os.path.join(a.out, "cache")
    t0 = time.time()

    # Section VI: meta-analysis of reported results
    M = load_meta(os.path.join(HERE, "data", "meta"))
    t3, st = meta_statistics(M)
    t3.to_csv(os.path.join(a.out, "table3_reported_eer.csv"), index=False)
    json.dump({k: float(v) for k, v in st.items()}, open(os.path.join(a.out, "meta_statistics.json"), "w"), indent=1)
    print("Table III\n", t3.to_string(index=False))
    plots.fig_reported_eer(M, os.path.join(fig_dir, "reported_eer.pdf"))

    # Section VII: benchmark
    data = load_all(a.data_root, DATASETS, cache_dir=cache)
    models = get_models(data, weights, mode=a.mode, epochs=a.epochs)
    G, R, scores5 = run_benchmark(data, models)
    G.to_csv(os.path.join(a.out, "osv_benchmark_results.csv"), index=False)
    R.to_csv(os.path.join(a.out, "osv_benchmark_k5_extended.csv"), index=False)
    print("\nTable VII (k = 5)\n", R[["dataset", "baseline", "EERg", "lo", "hi", "EERu", "FRR", "FAR"]].to_string(index=False))
    plots.fig_eer_vs_k(G, os.path.join(fig_dir, "benchmark_references.png"))  # Fig. 4
    plots.fig_det(scores5, os.path.join(fig_dir, "supp_det_curves.png"))
    plots.fig_per_writer(scores5, os.path.join(fig_dir, "supp_per_writer_eer.png"))

    # duplicate images (Section VII-D)
    dup = pd.DataFrame([duplicate_report(n, data[n]["w"], data[n]["g"], data[n]["h"]) for n in DATASETS])
    dup.to_csv(os.path.join(a.out, "duplicates.csv"), index=False)
    print("\nExact duplicate image files\n", dup.to_string(index=False))
    Dd = run_dedup(data, models)
    Dd.to_csv(os.path.join(a.out, "osv_benchmark_dedup.csv"), index=False)
    print("\nk = 5 with and without the duplicate test images\n", Dd.to_string(index=False))

    D = None
    if not a.skip_domain:
        D = run_domain(data, weights, models["BHSig260-Bengali"][0], mode=a.mode, epochs=a.epochs)
        D.to_csv(os.path.join(a.out, "osv_benchmark_domain.csv"), index=False)
        print("\nTable VIII\n", D.to_string(index=False))

    if a.compare:
        compare_with_expected(a.out, st, G, R, Dd, D)
    print(f"\nAll outputs are in {os.path.abspath(a.out)}  ({time.time() - t0:.0f}s)")


def compare_with_expected(out, st, G, R, Dd, D, tol=0.10):
    """Write compare_*.csv files with the new values, the expected values and their difference."""
    exp = os.path.join(HERE, "expected")
    chk = check_against_paper(st)
    chk.to_csv(os.path.join(out, "compare_meta.csv"), index=False)
    print(f"\nSection VI: {int(chk.match.sum())} of {len(chk)} statistics as in the paper")
    checks = [("all_k", G, "osv_benchmark_results.csv", ["baseline", "dataset", "k"], ["EERg", "lo", "hi", "EERu"]),
              ("k5", R, "osv_benchmark_k5_extended.csv", ["baseline", "dataset"],
               ["EERg", "lo", "hi", "EERu", "FRR", "FAR", "acc_testthr", "acc_fixed", "FAR_testthr",
                "FRR_testthr", "EER_random", "wr_eer0", "wr_eer30", "eu_med"]),
              ("dedup", Dd, "osv_benchmark_dedup.csv", ["dataset", "baseline", "test_set"], ["EERg", "lo", "hi", "EERu"])]
    if D is not None:
        checks.append(("domain", D, "osv_benchmark_domain.csv", ["training", "baseline"], ["EERg", "lo", "hi", "EERu"]))
    for slug, new, f, keys, cols in checks:
        tab, worst, ok = compare(new, pd.read_csv(os.path.join(exp, f)), keys, cols, tol=tol)
        tab.to_csv(os.path.join(out, f"compare_{slug}.csv"), index=False)
        print(f"{f:32s} largest difference {worst:.2f} percentage points")


if __name__ == "__main__":
    main()
