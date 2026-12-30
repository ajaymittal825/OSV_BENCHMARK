"""Meta-analysis of reported results (Section VI): Tables III-VI and the statistics quoted in the text.

Data files (data/meta/):
  reported_eer.csv       first group: EERs on GPDS, CEDAR and MCYT-75 with their protocol; the rows with
                         primary = 1 (one value per method and subset, the one with the most references)
                         are used in the statistics
  pair_protocol_eer.csv  second group: EERs of recent writer-independent models on CEDAR and BHSig260 (Table V)
  global_vs_user.csv     the same model under global and user thresholds (Table IV)
  cross_dataset_eer.csv  published cross-dataset EERs (Table VI)
"""

import os

import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


def load_meta(meta_dir):
    f = lambda n: pd.read_csv(os.path.join(meta_dir, n))
    return dict(eer=f("reported_eer.csv"), pair=f("pair_protocol_eer.csv"),
                thr=f("global_vs_user.csv"), cross=f("cross_dataset_eer.csv"))


def table3(p):
    """Table III: median and range of the first group by dataset and period."""
    p = p.assign(period=["<2017" if y < 2017 else "2017+" for y in p.year])
    t = (p.groupby(["dataset", "period"]).eer.agg(["count", "median", "min", "max"]).round(2)
         .rename(columns={"count": "n"}).reset_index())
    order = {"GPDS": 0, "CEDAR": 1, "MCYT-75": 2, "<2017": 0, "2017+": 1}
    return t.sort_values(["dataset", "period"], key=lambda c: c.map(order)).reset_index(drop=True)


def meta_statistics(M):
    """Every number of Section VI that is computed from the compiled data."""
    d = M["eer"]; p = d[d.primary == 1]
    s = dict(first_group_n=len(p), first_group_all_rows=len(d), second_group_n=len(M["pair"]),
             second_group_methods=M["pair"].method.nunique())
    for ds, x in [("GPDS", p[p.dataset == "GPDS"]), ("CEDAR", p[p.dataset == "CEDAR"]),
                  ("MCYT-75", p[p.dataset == "MCYT-75"]), ("all", p)]:
        a = x[x.year < 2017].eer; b = x[x.year >= 2017].eer
        s[f"{ds}_n"] = len(x); s[f"{ds}_median_before"] = a.median(); s[f"{ds}_median_after"] = b.median()
        s[f"{ds}_p_MWU"] = mannwhitneyu(a, b).pvalue
    s["threshold_not_stated"] = int((p.threshold == "not stated").sum())
    s["threshold_user"] = int((p.threshold == "user").sum())
    s["threshold_stated_before_2017"] = int(((p.year < 2017) & (p.threshold != "not stated")).sum())
    r = M["thr"].eer_global / M["thr"].eer_user
    s.update(ratio_n=len(r), ratio_min=r.min(), ratio_max=r.max(), ratio_median=r.median())
    n = p.dropna(subset=["refs"])
    rho, pv = spearmanr(n.refs, n.eer); s.update(spearman_rho=rho, spearman_p=pv, spearman_n=len(n))
    for ds in ["GPDS", "MCYT-75", "CEDAR"]:
        m = n[n.dataset == ds]; rho, pv = spearmanr(m.refs, m.eer)
        s[f"spearman_rho_{ds}"] = rho; s[f"spearman_p_{ds}"] = pv
    y = p[p.year >= 2017]; wd = y[y.type == "WD"].eer; wi = y[y.type == "WI"].eer
    s.update(post2017_WD_n=len(wd), post2017_WD_median=wd.median(), post2017_WI_n=len(wi),
             post2017_WI_median=wi.median(), post2017_WD_vs_WI_p=mannwhitneyu(wd, wi).pvalue)
    return table3(p), s


# Values printed in the paper (Section VI)
PAPER = {
    "first_group_n": 71, "second_group_n": 29, "second_group_methods": 11,
    "GPDS_n": 25, "CEDAR_n": 26, "MCYT-75_n": 20,
    "GPDS_median_before": 12.83, "GPDS_median_after": 2.80, "CEDAR_median_before": 6.02, "CEDAR_median_after": 2.58,
    "MCYT-75_median_before": 9.57, "MCYT-75_median_after": 3.45, "all_median_before": 8.33, "all_median_after": 2.95,
    "CEDAR_p_MWU": 0.015, "MCYT-75_p_MWU": 0.0011, "all_p_MWU": 5.3e-8,
    "threshold_not_stated": 57, "threshold_user": 14, "threshold_stated_before_2017": 0,
    "ratio_n": 11, "ratio_min": 2.06, "ratio_max": 3.31, "ratio_median": 2.21,
    "spearman_rho": -0.16, "spearman_p": 0.18, "spearman_n": 69,
    "spearman_rho_GPDS": -0.48, "spearman_p_GPDS": 0.017, "spearman_rho_MCYT-75": -0.21, "spearman_p_MCYT-75": 0.38,
    "spearman_rho_CEDAR": 0.16, "spearman_p_CEDAR": 0.45,
    "post2017_WD_n": 30, "post2017_WD_median": 2.85, "post2017_WI_n": 8, "post2017_WI_median": 3.19,
    "post2017_WD_vs_WI_p": 0.36,
}


def check_against_paper(s):
    """Compare each statistic with the value printed in the paper, at the precision printed there."""
    rows = []
    for k, v in PAPER.items():
        got = s[k]; txt = repr(v)
        if isinstance(v, int):
            ok = int(round(got)) == v
        elif "e" in txt:
            ok = float(f"{got:.1e}") == v
        else:
            d = len(txt.split(".")[1])   # half-up rounding, as printed in the paper (2.845 -> 2.85)
            ok = abs(got - v) <= 0.5 * 10 ** -d + 1e-9
        rows.append(dict(statistic=k, paper=v, recomputed=got, match=bool(ok)))
    rows.append(dict(statistic="GPDS_p_MWU", paper="< 0.0001", recomputed=s["GPDS_p_MWU"],
                     match=bool(s["GPDS_p_MWU"] < 1e-4)))
    return pd.DataFrame(rows)
