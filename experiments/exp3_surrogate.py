"""Experiment 3: can a small decision tree imitate a black box faithfully?

Steps (run from the repository root):
    python -m experiments.exp3_surrogate run       # black boxes + surrogate trees, 20 blocks (about 30-40 min, resumable)
    python -m experiments.exp3_surrogate analyze   # mean +- 95% CI, Friedman ANOVA, eta squared, Wilcoxon-Holm, Wilcoxon r
    python -m experiments.exp3_surrogate figures   # fidelity/AUROC vs depth, and one depth-3 surrogate tree
    python -m experiments.exp3_surrogate all       # analyze + figures

Design: block = fold 0 of each of the 20 repeats (the same patient-wise splits as Experiments 1 and 2).
For GradBoost and RandomForest, a DecisionTreeRegressor is trained on the training visits to imitate the
black box's predicted probability (the surrogate). As a baseline, a DecisionTreeClassifier of the same depth
is trained directly on the true outcome. Numeric features are not scaled, so tree rules read in real units.
Fidelity on the test visits: R2 between tree and black-box probabilities, and agreement of high-risk labels
at the threshold = training readmission rate (as in Experiment 1).
"""
import argparse
import itertools
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from scipy.stats import t as t_dist
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from src.config import COLORS, EXP2, EXP3, N_REPEATS
from src.cv import splits
from src.data import load_data
from src.models import make_models
from src.stats import eta_squared, holm, rank_biserial, wilcoxon_r

warnings.filterwarnings("ignore")
LONG = EXP3 / "surrogate_long.csv"
BLACK_BOXES = ["GradBoost", "RandomForest"]
DEPTHS = [1, 2, 3, 4, 5, 6, 8]
READABLE_DEPTH = 3          # the tree drawn in the figure


def tree_encoder(numeric_cols, categorical_cols):
    """Numeric columns as they are (readable thresholds), categorical columns one-hot."""
    return ColumnTransformer([
        ("num", "passthrough", numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ], verbose_feature_names_out=False)


def surrogate(depth):
    return DecisionTreeRegressor(max_depth=depth, random_state=0)


def direct_tree(depth):
    return DecisionTreeClassifier(max_depth=depth, random_state=0)


def run():
    """Fit the black boxes, the surrogate trees and the direct trees in each of the 20 blocks.
    Saves after every block; a stopped run continues where it left off."""
    X, y, groups, num, cat = load_data()
    EXP3.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(LONG)["repeat"]) if LONG.exists() else set()
    start = time.time()
    for repeat in range(N_REPEATS):
        if repeat in done:
            continue
        tr, te = splits(X, y, groups, repeat)[0]                       # fold 0, as in Experiment 2
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        thr = ytr.mean()
        enc = tree_encoder(num, cat).fit(Xtr)
        Ztr, Zte = enc.transform(Xtr), enc.transform(Xte)
        rows = []
        for d in DEPTHS:                                                # baseline: tree on the true outcome
            p = direct_tree(d).fit(Ztr, ytr).predict_proba(Zte)[:, 1]
            rows.append(dict(repeat=repeat, black_box="none", tree="direct", depth=d,
                             auroc=roc_auc_score(yte, p), r2=np.nan, agreement=np.nan))
        models = make_models(list(X.columns), num, cat, sparse_logreg=False)
        for name in BLACK_BOXES:
            bb = models[name].fit(Xtr, ytr)
            ptr, pte = bb.predict_proba(Xtr)[:, 1], bb.predict_proba(Xte)[:, 1]
            rows.append(dict(repeat=repeat, black_box=name, tree="black_box", depth=np.nan,
                             auroc=roc_auc_score(yte, pte), r2=np.nan, agreement=np.nan))
            for d in DEPTHS:
                ps = surrogate(d).fit(Ztr, ptr).predict(Zte)
                rows.append(dict(repeat=repeat, black_box=name, tree="surrogate", depth=d,
                                 auroc=roc_auc_score(yte, ps), r2=r2_score(pte, ps),
                                 agreement=np.mean((ps >= thr) == (pte >= thr))))
            print(f"  repeat {repeat} {name}: AUROC {rows[-len(DEPTHS) - 1]['auroc']:.4f}, "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
        print(f"repeat {repeat} saved", flush=True)


def _mean_ci(v):
    v = np.asarray(v, float)
    return v.mean(), t_dist.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def _effects(a, b):
    """Mean difference a - b with 95% CI, Wilcoxon r, rank-biserial, Wilcoxon p (and Cohen's d, CSV only)."""
    d = np.asarray(a) - np.asarray(b)
    m, ci = _mean_ci(d)
    return dict(diff=m, ci=ci, cohen_d=m / d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0,
                rank_biserial=rank_biserial(d), wilcoxon_r=wilcoxon_r(d),
                a_better_in=f"{(d > 0).sum()}/{len(d)}",
                p=wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0)   # identical trees (depth 1): no difference


def analyze():
    L = pd.read_csv(LONG).sort_values("repeat")
    exp2 = pd.read_csv(EXP2 / "importance_long.csv").query("method == 'test_auroc'")

    # 1. summary: mean +- 95% CI over the 20 blocks
    rows = []
    for (bb, tree, depth), g in L.groupby(["black_box", "tree", "depth"], dropna=False):
        row = dict(black_box=bb, tree=tree, depth=depth)
        for m in ["auroc", "r2", "agreement"]:
            if g[m].notna().all():
                row[m], row[m + "_ci"] = _mean_ci(g[m])
        rows.append(row)
    for name in ["LogReg", "EBM"]:                                      # interpretable models, same blocks (Exp 2)
        row = dict(black_box="none", tree=name, depth=np.nan)
        row["auroc"], row["auroc_ci"] = _mean_ci(exp2[exp2.model == name].sort_values("repeat")["importance"])
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(EXP3 / "surrogate_summary.csv", index=False)

    # check: the black boxes are the same models as in Experiment 2
    for name in BLACK_BOXES:
        a = L[(L.black_box == name) & (L.tree == "black_box")]["auroc"].values
        b = exp2[exp2.model == name].sort_values("repeat")["importance"].values
        print(f"check {name}: largest AUROC difference to Experiment 2 = {np.abs(a - b).max():.2e}")

    # 2. statistics
    stats = []
    for name in BLACK_BOXES:
        sur = L[(L.black_box == name) & (L.tree == "surrogate")].pivot(index="repeat", columns="depth")
        for m in ["r2", "agreement", "auroc"]:                          # does depth matter?
            res = friedmanchisquare(*[sur[m][d] for d in DEPTHS])
            eta2, partial_eta2 = eta_squared(sur[m][DEPTHS].values)
            stats.append(dict(black_box=name, test="Friedman across depths", measure=m, comparison="all depths",
                              statistic=res.statistic, p=res.pvalue,
                              kendall_W=res.statistic / (N_REPEATS * (len(DEPTHS) - 1)),
                              eta2=eta2, partial_eta2=partial_eta2))
        direct = L[L.tree == "direct"].pivot(index="repeat", columns="depth")["auroc"]
        bb = L[(L.black_box == name) & (L.tree == "black_box")].set_index("repeat")["auroc"]
        fam = []
        for d in DEPTHS:                                                # surrogate vs direct tree, same depth
            fam.append(dict(black_box=name, test="Wilcoxon", measure="auroc",
                            comparison=f"surrogate - direct tree, depth {d}",
                            **_effects(sur["auroc"][d].values, direct[d].values)))
        for d in DEPTHS:                                                # surrogate vs its black box
            fam.append(dict(black_box=name, test="Wilcoxon", measure="auroc",
                            comparison=f"surrogate depth {d} - black box",
                            **_effects(sur["auroc"][d].values, bb.values)))
        F = pd.DataFrame(fam)
        F["holm_p"] = holm(F["p"].values)
        stats += F.to_dict("records")
    T = pd.DataFrame(stats)
    T.to_csv(EXP3 / "surrogate_stats.csv", index=False)

    with pd.option_context("display.width", 200):
        print(S.round(4).to_string(index=False))
        print(T.drop(columns=["cohen_d", "rank_biserial"], errors="ignore").round(4).to_string(index=False))


def figures():
    S = pd.read_csv(EXP3 / "surrogate_summary.csv")
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    panels = [("r2", "R² with black-box risk", "Copies the risk better\nwith depth"),
              ("agreement", "Same high-risk label (share)", "Agrees on the label\nmore with depth"),
              ("auroc", "AUROC on the true outcome", "Stays below GradBoost\nand EBM")]
    markers = {"GradBoost": "o", "RandomForest": "s"}
    for ax, (m, ylabel, title) in zip(axes, panels):
        for name in BLACK_BOXES:
            g = S[(S.black_box == name) & (S.tree == "surrogate")].sort_values("depth")
            ax.errorbar(g.depth, g[m], yerr=g[m + "_ci"], color=COLORS[name], marker=markers[name], ms=3.5,
                        lw=1.2, capsize=2, label=f"Surrogate of {name}")
        if m == "auroc":
            g = S[S.tree == "direct"].sort_values("depth")
            ax.errorbar(g.depth, g.auroc, yerr=g.auroc_ci, color="#6B6B6B", marker="^", ms=3.5, lw=1.2,
                        ls="--", capsize=2, label="Tree on true outcome")
            for name, ls in [("GradBoost", ":"), ("EBM", "-.")]:
                row = S[S.tree == ("black_box" if name == "GradBoost" else name)]
                row = row[row.black_box == "GradBoost"] if name == "GradBoost" else row
                ax.axhline(row.auroc.iloc[0], color=COLORS[name], lw=0.9, ls=ls)
                ax.text(8.3, row.auroc.iloc[0], name, color=COLORS[name] if name == "EBM" else "#B4501F",
                        fontsize=7, va="center")
        ax.set_xticks(DEPTHS)
        ax.set_xlabel("Tree depth")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.margins(0.04)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    # Methods:
    # 1. 20 blocks: fold 0 of each of the 20 patient-wise repeats (about 79,000 training, 20,000 test visits).
    # 2. A regression tree of each depth was fitted to the black box's predicted risk on the training visits.
    # 3. Fidelity on test visits: R² to the black-box risk; share of visits given the same high-risk label
    #    at the threshold = training readmission rate.
    # 4. AUROC of each tree on the true outcome, against a tree of the same depth fitted to the outcome itself;
    #    horizontal lines: GradBoost and EBM AUROC on the same blocks.
    # 5. Points: mean over the 20 blocks; bars: 95% t-interval.
    fig.savefig(EXP3 / "fidelity_vs_depth.png")
    plt.close(fig)

    # one readable surrogate tree: GradBoost, depth 3, repeat 0
    X, y, groups, num, cat = load_data()
    tr, _ = splits(X, y, groups, 0)[0]
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    enc = tree_encoder(num, cat).fit(Xtr)
    bb = make_models(list(X.columns), num, cat, sparse_logreg=False)["GradBoost"].fit(Xtr, ytr)
    t = surrogate(READABLE_DEPTH).fit(enc.transform(Xtr), bb.predict_proba(Xtr)[:, 1])
    fig, ax = plt.subplots(figsize=(13, 4.6))
    plot_tree(t, feature_names=list(enc.get_feature_names_out()), filled=True, impurity=False,
              precision=3, rounded=True, fontsize=9, ax=ax)
    # Methods:
    # 1. Repeat 0, fold 0: GradBoost trained on the training visits.
    # 2. A regression tree of depth 3 fitted to GradBoost's predicted risk on the same visits.
    # 3. Each box: the rule, the number of training visits and the mean predicted risk (value); darker = higher risk.
    fig.savefig(EXP3 / "surrogate_tree_depth3.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "analyze", "figures", "all"])
    a = ap.parse_args()
    if a.step == "run": run()
    if a.step in ("analyze", "all"): analyze()
    if a.step in ("figures", "all"): figures()
