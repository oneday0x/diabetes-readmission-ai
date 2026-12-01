"""Experiment 1: how accurate is each model?

Steps (run from the repository root):
    python -m experiments.exp1_performance run          # 20 x 5 patient-wise CV, 4 models (several hours)
    python -m experiments.exp1_performance analyze      # all statistics, from the saved fold scores (seconds)
    python -m experiments.exp1_performance calibration  # calibration curves, repeat 0 (minutes)
    python -m experiments.exp1_performance figures      # violin plots with error bars
    python -m experiments.exp1_performance all          # analyze + figures

Add --quick to `run` to do 1 repeat only (a fast check that everything works).
"""
import argparse
import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, rankdata
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src import stats as S
from src.config import COLORS, EXP1, MODELS, N_FOLDS, N_REPEATS
from src.cv import fold_measures, splits
from src.data import load_data
from src.models import make_models

RAW = EXP1 / "results_measures_4models.csv"
MAT = EXP1 / "matrices4"
# the order used in the development notebook; it fixes the bootstrap random numbers
MEASURES = ["auroc_macro", "auprc_macro", "f1_macro", "ppv_macro", "tpr_macro",
            "auroc_micro", "auprc_micro", "f1_micro", "brier",
            "auroc_weighted", "auprc_weighted", "f1_weighted", "ppv_micro", "ppv_weighted", "tpr_micro", "tpr_weighted"]
PAIRS = list(itertools.combinations(MODELS, 2))


def run(quick=False):
    """Train and test the 4 models on 20 x 5 patient-wise folds; save every fold's 16 measures."""
    X, y, groups, num, cat = load_data()
    models = make_models(list(X.columns), num, cat, sparse_logreg=True)
    EXP1.mkdir(parents=True, exist_ok=True)
    rows, start = [], time.time()
    for repeat in range(1 if quick else N_REPEATS):
        for fold, (tr, te) in enumerate(splits(X, y, groups, repeat)):
            thr = y.iloc[tr].mean()                       # training prevalence = decision threshold
            for name, mdl in models.items():
                p = clone(mdl).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
                rows.append({"repeat": repeat, "fold": fold, "model": name, "threshold": thr,
                             **fold_measures(y.iloc[te], p, thr)})
        out = EXP1 / ("results_measures_quick.csv" if quick else RAW.name)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"repeat {repeat} done, {(time.time() - start) / 60:.1f} min")


def analyze():
    """Everything that is computed from the saved fold scores."""
    raw = pd.read_csv(RAW)
    measure_cols = [c for c in raw.columns if c not in ["repeat", "fold", "model", "threshold"]]

    # 1) 20 x 4 block matrices (block = mean of the 5 folds of one repeat)
    MAT.mkdir(exist_ok=True)
    blocks = raw.groupby(["repeat", "model"])[measure_cols].mean().reset_index()
    M = {}
    for m in measure_cols:
        t = blocks.pivot(index="repeat", columns="model", values=m)[MODELS]
        t.index = ["r" + str(i).zfill(2) for i in t.index]; t.index.name = "block"
        t.to_csv(MAT / f"{m}.csv"); M[m] = t.values

    # 2) Friedman ANOVA + Wilcoxon + Holm, and assumption checks
    fw = pd.DataFrame([{"measure": m, **S.friedman_wilcoxon(M[m], MODELS)} for m in sorted(M)])
    fw.to_csv(EXP1 / "friedman_wilcoxon_python_4models.csv", index=False)
    pd.DataFrame([{"measure": m, **S.assumption_checks(M[m], MODELS)} for m in sorted(M)]) \
        .to_csv(EXP1 / "assumption_checks_4models.csv", index=False)

    # 3) the six correction procedures compared
    names = [f"{a}-{b}" for a, b in PAIRS]
    rows = []
    for _, r in fw.iterrows():
        p = np.array([r[f"{pr} raw"] for pr in names])
        adj = {k: f(p) for k, f in S.CORRECTIONS.items()}
        rows += [{"measure": r["measure"], "pair": pr, "raw_p": p[j], **{k: adj[k][j] for k in adj}}
                 for j, pr in enumerate(names)]
    pd.DataFrame(rows).to_csv(EXP1 / "multiple_correction_comparison_4models.csv", index=False)

    # 4) effect sizes with bootstrap CIs, and Kendall's W (Brier sign flipped: positive = better)
    rng = np.random.default_rng(0)
    eff, kw = [], []
    for m in MEASURES:
        X = (-1 if m == "brier" else 1) * M[m]
        kw.append({"measure": m, "kendalls_W": S.kendalls_w(X)})
        for a, b in itertools.combinations(range(4), 2):
            eff.append({"measure": m, "pair": f"{MODELS[a]} vs {MODELS[b]}", **S.pair_effects(X[:, a] - X[:, b], rng)})
    pd.DataFrame(eff).to_csv(EXP1 / "effect_sizes_ci_4models.csv", index=False)
    pd.DataFrame(kw).to_csv(EXP1 / "kendalls_w_4models.csv", index=False)

    # 5) confidence intervals: 20-block t-interval and Nadeau-Bengio
    raw_sorted = raw.sort_values(["repeat", "fold"])
    rm, rd = [], []
    for m in MEASURES:
        sign = -1 if m == "brier" else 1
        F = {mo: raw_sorted[raw_sorted.model == mo][m].values for mo in MODELS}
        for mo in MODELS:
            mean, hn, hb = S.intervals(F[mo])
            rm.append({"measure": m, "model": mo, "mean": mean,
                       "halfwidth_naive_20blocks": hn, "halfwidth_nadeau_bengio": hb})
        for a, b in PAIRS:
            mean, hn, hb = S.intervals(sign * (F[a] - F[b]))
            rd.append({"measure": m, "pair": f"{a} vs {b}", "mean_diff": mean,
                       "naive_low": mean - hn, "naive_high": mean + hn, "nb_low": mean - hb, "nb_high": mean + hb,
                       "nb_interval_excludes_0": (mean - hb > 0) or (mean + hb < 0)})
    pd.DataFrame(rm).to_csv(EXP1 / "ci_models_4models.csv", index=False)
    pd.DataFrame(rd).to_csv(EXP1 / "ci_differences_4models.csv", index=False)

    # 6) eta squared and partial eta squared, with bootstrap CIs
    W = pd.read_csv(EXP1 / "kendalls_w_4models.csv")
    rng, rng_pairs, B = np.random.default_rng(0), np.random.default_rng(1), 10000
    er, pr = [], []
    for m in sorted(M):
        X = M[m]; N, k = X.shape
        ssm, ssb, sse, sst = S.anova_parts(X)
        bm, bb, be, bt = S.anova_parts(X[rng.integers(0, N, size=(B, N))])
        e_b, p_b = bm / bt, bm / (bm + be)
        rmm, _, rse, rst = S.anova_parts(np.apply_along_axis(rankdata, 1, X))
        er.append(dict(measure=m, SS_model=ssm, SS_blocks=ssb, SS_error=sse,
                       F=(ssm / (k - 1)) / (sse / ((k - 1) * (N - 1))),
                       eta2=ssm / sst, eta2_lo=np.percentile(e_b, 2.5), eta2_hi=np.percentile(e_b, 97.5),
                       partial_eta2=ssm / (ssm + sse), partial_lo=np.percentile(p_b, 2.5), partial_hi=np.percentile(p_b, 97.5),
                       eta2_on_ranks=rmm / rst, partial_eta2_on_ranks=rmm / (rmm + rse)))
        idx_p = rng_pairs.integers(0, N, size=(B, N))
        for a in range(k):
            for b in range(a + 1, k):
                d = X[:, a] - X[:, b]
                t = d.mean() / (d.std(ddof=1) / np.sqrt(N))
                db = d[idx_p]; tb = db.mean(axis=1) / (db.std(axis=1, ddof=1) / np.sqrt(N))
                pb = tb ** 2 / (tb ** 2 + N - 1)
                pr.append(dict(measure=m, pair=f"{MODELS[a]} vs {MODELS[b]}", t=t, df=N - 1,
                               partial_eta2=t ** 2 / (t ** 2 + N - 1),
                               partial_lo=np.percentile(pb, 2.5), partial_hi=np.percentile(pb, 97.5)))
    eta = pd.DataFrame(er).merge(W, on="measure")
    eta["check_ranks_equal_W"] = np.isclose(eta["eta2_on_ranks"], eta["kendalls_W"], atol=1e-3)
    eta.to_csv(EXP1 / "eta_squared_4models.csv", index=False)
    pd.DataFrame(pr).to_csv(EXP1 / "partial_eta_squared_pairs_4models.csv", index=False)

    # 7) noise table: spread over the 20 blocks and over the 100 folds
    raw2 = raw.assign(accuracy=raw["f1_micro"])
    nt = [{"measure": m, "model": mo, "mean": d[m].mean(),
           "sd_blocks_20": d.groupby("repeat")[m].mean().std(ddof=1), "sd_folds_100": d[m].std(ddof=1)}
          for m in ["auroc_macro", "auprc_macro", "f1_macro", "ppv_macro", "tpr_macro", "accuracy", "brier"]
          for mo in MODELS for d in [raw2[raw2.model == mo]]]
    pd.DataFrame(nt).to_csv(EXP1 / "noise_table_4models.csv", index=False)
    print("Experiment 1 analysis saved in", EXP1)


def calibration():
    """Calibration curves of the 4 models, repeat 0, the 5 test folds pooled."""
    X, y, groups, num, cat = load_data()
    models = make_models(list(X.columns), num, cat, sparse_logreg=False)
    y_all, probs = [], {n: [] for n in models}
    for tr, te in splits(X, y, groups, 0):
        y_all.append(y.iloc[te].values)
        for n, mdl in models.items():
            probs[n].append(clone(mdl).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1])
    y_all = np.concatenate(y_all)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.5], [0, 0.5], "--", color="gray", label="Perfect calibration")
    for n in MODELS:
        p = np.concatenate(probs[n])
        frac, mean_p = calibration_curve(y_all, p, n_bins=10, strategy="quantile")
        ax.plot(mean_p, frac, "o-", color=COLORS[n], label=f"{n} (Brier {brier_score_loss(y_all, p):.4f})")
    ax.set_xlabel("Mean predicted probability (bin)"); ax.set_ylabel("Observed readmission rate (bin)")
    ax.set_title("Calibration, repeat 0 (5 folds pooled)"); ax.legend()
    fig.tight_layout(); fig.savefig(EXP1 / "calibration_4models.png", dpi=200)


def violin(ax, x, v, color, cut=2, half=0.35):
    """Smooth violin: density of the 20 values, tails 2 smoothing widths past the data."""
    kde = gaussian_kde(v); bw = kde.factor * v.std(ddof=1)
    yy = np.linspace(v.min() - cut * bw, v.max() + cut * bw, 300)
    d = kde(yy); d = d / d.max() * half
    ax.fill_betweenx(yy, x - d, x + d, facecolor=color, edgecolor=color, alpha=0.35, linewidth=1.2, zorder=1)


def figures():
    """Violin plots of 4 measures with both 95% intervals, centred on the mean."""
    ci = pd.read_csv(EXP1 / "ci_models_4models.csv")
    rng = np.random.default_rng(0)
    figs = {"violin_auroc_auprc": [("auroc_macro", "AUROC (macro)"), ("auprc_macro", "AUPRC (macro)")],
            "violin_f1_brier": [("f1_macro", "F1 (macro)"), ("brier", "Brier score (lower is better)")]}
    handles = [Line2D([0], [0], color="#1c2430", marker="o", linewidth=2.4, label="mean ± 95% CI over the 20 blocks"),
               Line2D([0], [0], color="#5b6572", linewidth=1.6, label="95% CI, Nadeau–Bengio corrected (approximate)"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markersize=6, label="one dot = one block")]
    for fname, panels in figs.items():
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
        for ax, (m, title) in zip(axes, panels):
            Mx = pd.read_csv(MAT / f"{m}.csv")[MODELS]
            for i, mo in enumerate(MODELS):
                v = Mx[mo].values
                violin(ax, i, v, COLORS[mo])
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=18, color=COLORS[mo], edgecolor="white", linewidth=0.5, zorder=3)
                r = ci[(ci.measure == m) & (ci.model == mo)].iloc[0]
                ax.errorbar(i, r["mean"], yerr=r["halfwidth_nadeau_bengio"], color="#5b6572", capsize=10, linewidth=1.6, zorder=4)
                ax.errorbar(i, r["mean"], yerr=r["halfwidth_naive_20blocks"], color="#1c2430", capsize=4, linewidth=2.4, marker="o", markersize=6, zorder=5)
            ax.set_xticks(range(4)); ax.set_xticklabels(MODELS, fontsize=11); ax.tick_params(axis="y", labelsize=11)
            ax.set_ylabel(title, fontsize=12); ax.set_title(title, fontsize=13)
            ax.grid(axis="y", color="#e3e6ea", linewidth=0.8); ax.set_axisbelow(True)
            for s in ["top", "right"]: ax.spines[s].set_visible(False)
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5)
        fig.tight_layout(rect=[0, 0.07, 1, 1]); fig.savefig(EXP1 / f"{fname}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "analyze", "calibration", "figures", "all"])
    ap.add_argument("--quick", action="store_true", help="run: 1 repeat only")
    a = ap.parse_args()
    if a.step == "run": run(a.quick)
    if a.step in ("analyze", "all"): analyze()
    if a.step == "calibration": calibration()
    if a.step in ("figures", "all"): figures()
