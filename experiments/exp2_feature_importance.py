"""Experiment 2: what does each model rely on?

Steps (run from the repository root):
    python -m experiments.exp2_feature_importance run          # SHAP + permutation, 20 blocks (about 3.5 h, resumable)
    python -m experiments.exp2_feature_importance analyze      # shares, agreement, stability, Friedman ANOVA
    python -m experiments.exp2_feature_importance figures      # top-10 and violin figures
    python -m experiments.exp2_feature_importance truth        # remove-and-retrain check (about 1.5 h, resumable)
    python -m experiments.exp2_feature_importance truth-stats  # statistics of the truth check
    python -m experiments.exp2_feature_importance all          # analyze + figures + truth-stats

Design: block = fold 0 of each of the 20 repeats (the same patient-wise splits as Experiment 1).
SHAP on 200 random test rows per block, permutation importance on 5,000 rows with 5 shuffles.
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
from matplotlib.lines import Line2D
from scipy.stats import friedmanchisquare, gaussian_kde, rankdata, spearmanr, wilcoxon
from scipy.stats import t as t_dist
from sklearn.metrics import roc_auc_score

from src import importance as I
from src.config import COLORS, EXP2, MODELS, N_REPEATS
from src.cv import splits
from src.data import load_data
from src.models import make_models
from src.stats import holm, t_halfwidth

warnings.filterwarnings("ignore")
LONG = EXP2 / "importance_long.csv"
TRUTH = EXP2 / "truth_check_long.csv"
N_PERM_ROWS, N_SHAP_ROWS, KS = 5000, 200, [2, 5]
METHODS = ["SHAP", "permutation"]


def run():
    """SHAP and permutation importance for the 4 models in each of the 20 blocks.
    Saves after every block; a stopped run continues where it left off."""
    X, y, groups, num, cat = load_data()
    EXP2.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(LONG)["repeat"]) if LONG.exists() else set()
    start = time.time()
    for repeat in range(N_REPEATS):
        if repeat in done:
            continue
        tr, te = splits(X, y, groups, repeat)[0]                       # fold 0
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        perm_rows = np.random.default_rng(repeat).choice(len(Xte), size=N_PERM_ROWS, replace=False)
        shap_rows = perm_rows[:N_SHAP_ROWS]
        rows = []
        add = lambda mo, me, s: rows.extend(dict(repeat=repeat, fold=0, model=mo, method=me, feature=f, importance=v)
                                            for f, v in s.items())
        for name, m in make_models(list(X.columns), num, cat, sparse_logreg=False).items():
            m.fit(Xtr, ytr)
            auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
            rows.append(dict(repeat=repeat, fold=0, model=name, method="test_auroc", feature="", importance=auc))
            add(name, "permutation", I.perm_importance(m, Xte.iloc[perm_rows], yte.iloc[perm_rows], seed=repeat))
            add(name, "SHAP", I.shap_importance(name, m, Xtr, Xte.iloc[shap_rows], num, cat))
            print(f"  repeat {repeat} {name}: AUROC {auc:.4f}, {(time.time() - start) / 60:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(LONG, mode="a", header=not LONG.exists(), index=False)
        print(f"repeat {repeat} saved", flush=True)


def _shares():
    d = pd.read_csv(LONG)
    imp = d[d.method != "test_auroc"].copy()
    imp["share"] = imp["importance"].clip(lower=0) / imp.groupby(["repeat", "model", "method"])["importance"] \
        .transform(lambda s: s.clip(lower=0).sum())
    return imp


def analyze():
    """Mean share +- 95% CI, agreement between methods and models, stability, Friedman ANOVA."""
    imp = _shares()
    n = imp["repeat"].nunique()
    S = imp.groupby(["model", "method", "feature"])["share"].agg(["mean", "std"]).reset_index()
    q = t_dist.ppf(0.975, n - 1)
    S["ci_halfwidth"] = q * S["std"] / np.sqrt(n)
    S["rank"] = S.groupby(["model", "method"])["mean"].rank(ascending=False)
    S.to_csv(EXP2 / "importance_summary.csv", index=False)

    V = imp.pivot_table(index=["repeat", "model", "method"], columns="feature", values="share")
    mean_ci = lambda x: dict(zip(["mean", "ci"], (np.mean(x), q * np.std(x, ddof=1) / np.sqrt(len(x)))))
    rows = []
    for mo in MODELS:
        r = [spearmanr(V.loc[(k, mo, "SHAP")], V.loc[(k, mo, "permutation")])[0] for k in range(n)]
        rows.append(dict(kind="SHAP vs permutation", model=mo, method="", **mean_ci(r)))
    for me in METHODS:
        for a, b in itertools.combinations(MODELS, 2):
            r = [spearmanr(V.loc[(k, a, me)], V.loc[(k, b, me)])[0] for k in range(n)]
            rows.append(dict(kind="model vs model", model=f"{a} vs {b}", method=me, **mean_ci(r)))
        W = [I.kendalls_w_rankings(np.vstack([rankdata(-V.loc[(k, mo, me)].values) for mo in MODELS])) for k in range(n)]
        rows.append(dict(kind="Kendall's W of 4 models", model="all", method=me, **mean_ci(W)))
    for mo in MODELS:
        for me in METHODS:
            r = [spearmanr(V.loc[(i, mo, me)], V.loc[(j, mo, me)])[0] for i, j in itertools.combinations(range(n), 2)]
            rows.append(dict(kind="stability between blocks", model=mo, method=me, mean=np.mean(r), ci=np.nan, min=np.min(r)))
    A = pd.DataFrame(rows); A.to_csv(EXP2 / "agreement_stability.csv", index=False)

    F = []
    for me in METHODS:
        for f in S[S["rank"] <= 5]["feature"].unique():
            M = np.column_stack([V.loc[(slice(None), mo, me), f].values for mo in MODELS])
            chi2, p = friedmanchisquare(*M.T)
            F.append(dict(method=me, feature=f, chi2=chi2, p=p))
    F = pd.DataFrame(F); F["holm_p"] = holm(F["p"].values)
    F.to_csv(EXP2 / "friedman_top_features.csv", index=False)
    print(A.round(3).to_string(index=False))


# readable names for the figures (the data keeps the original column names)
LABELS = {
    "number_inpatient": "Prior inpatient stays", "discharge_disposition_id": "Discharge destination",
    "medical_specialty": "Admitting specialty", "diag_1_group": "Primary diagnosis group",
    "diag_2_group": "Secondary diagnosis group", "diag_3_group": "Third diagnosis group",
    "payer_code": "Payer (insurance)", "number_diagnoses": "Number of diagnoses",
    "number_emergency": "Prior emergency visits", "number_outpatient": "Prior outpatient visits",
    "diabetesMed": "On diabetes medication", "insulin": "Insulin", "age": "Age group",
    "admission_source_id": "Admission source", "admission_type_id": "Admission type",
    "num_medications": "Number of medications", "num_lab_procedures": "Number of lab tests",
    "time_in_hospital": "Days in hospital", "metformin": "Metformin", "A1Cresult": "HbA1c result",
}
label = lambda f: LABELS.get(f, f)
TOP3 = ["number_inpatient", "discharge_disposition_id", "medical_specialty"]
BAND = "#f1f3f5"


def _violin(ax, x, v, color, half=0.35):
    if v.std() == 0:
        return
    kde = gaussian_kde(v); bw = kde.factor * v.std(ddof=1)
    yy = np.linspace(max(0, v.min() - 2 * bw), v.max() + 2 * bw, 300)          # a share cannot be below 0
    d = kde(yy); d = d / d.max() * half
    ax.fill_betweenx(yy, x - d, x + d, facecolor=color, edgecolor=color, alpha=0.35, linewidth=1.2, zorder=1)


def _clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def figures():
    imp, S = _shares(), pd.read_csv(EXP2 / "importance_summary.csv")
    rng = np.random.default_rng(0)
    for me in METHODS:                                                          # violins of the top 3 features
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
        for ax, f in zip(axes, TOP3):
            for i, mo in enumerate(MODELS):
                v = 100 * imp[(imp.method == me) & (imp.model == mo) & (imp.feature == f)]["share"].values
                _violin(ax, i, v, COLORS[mo])
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=18, color=COLORS[mo], edgecolor="white", linewidth=0.5, zorder=3)
                ax.errorbar(i, v.mean(), yerr=t_halfwidth(v), color="#1c2430", capsize=5, linewidth=2.2, marker="o", markersize=6, zorder=4)
            ax.set_xticks(range(4)); ax.set_xticklabels(MODELS, fontsize=11)
            ax.set_title(label(f), fontsize=13)
            ax.set_ylabel(f"Share of the model's {me} importance (%)", fontsize=11)
            ax.grid(axis="y", color="#e3e6ea"); ax.set_axisbelow(True); _clean(ax)
        h = [Line2D([0], [0], color="#1c2430", marker="o", linewidth=2.2, label="Mean ± 95% CI over the 20 blocks"),
             Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markersize=6, label="One dot = one block")]
        fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10.5)
        fig.tight_layout(rect=[0, 0.07, 1, 1]); fig.savefig(EXP2 / f"violin_top3_{me}.png", dpi=200); plt.close(fig)

    order_models = MODELS                                                       # top to bottom inside each row, same as the legend
    offsets = {mo: 0.27 - 0.18 * i for i, mo in enumerate(order_models)}
    for me in METHODS:                                                          # top-10 dot plot with error bars
        top = S[S.method == me].groupby("feature")["mean"].mean().sort_values(ascending=False).head(10).index
        rows = list(top[::-1])                                                  # most important at the top
        fig, ax = plt.subplots(figsize=(11, 6.8))
        for r in range(len(rows)):                                              # a light band on every other feature
            if (len(rows) - 1 - r) % 2 == 0:
                ax.axhspan(r - 0.5, r + 0.5, color=BAND, zorder=0, linewidth=0)
        for mo in order_models:
            g = S[(S.method == me) & (S.model == mo)].set_index("feature").loc[rows]
            ax.errorbar(100 * g["mean"], np.arange(len(rows)) + offsets[mo], xerr=100 * g["ci_halfwidth"],
                        fmt="o", color=COLORS[mo], capsize=3.5, markersize=6, linewidth=1.6, label=mo, zorder=3)
        ax.set_ylim(-0.5, len(rows) - 0.5); ax.set_xlim(left=0)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([label(f) for f in rows], fontsize=11.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"Share of the model's total {me} importance (%)\nDot = mean over the 20 blocks · bar = 95% CI", fontsize=11)
        ax.grid(axis="x", color="#e3e6ea", zorder=1); ax.set_axisbelow(True); _clean(ax); ax.spines["left"].set_visible(False)
        ax.legend(frameon=False, fontsize=10.5, loc="lower right", title="Model", title_fontsize=10.5)
        fig.tight_layout(); fig.savefig(EXP2 / f"top10_{me}.png", dpi=200); plt.close(fig)


def truth():
    """Retrain without each model's top-k SHAP features, and without k random other features."""
    X, y, groups, num, cat = load_data()
    cols = list(X.columns)
    S = pd.read_csv(EXP2 / "importance_summary.csv")
    ranking = {mo: S[(S.model == mo) & (S.method == "SHAP")].sort_values("rank")["feature"].tolist() for mo in MODELS}
    base = pd.read_csv(LONG).query("method == 'test_auroc'")
    done = set(pd.read_csv(TRUTH)["repeat"]) if TRUTH.exists() else set()
    start = time.time()
    for repeat in range(N_REPEATS):
        if repeat in done:
            continue
        tr, te = splits(X, y, groups, repeat)[0]
        Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
        rng = np.random.default_rng(1000 + repeat)
        rows = []
        for name in MODELS:
            auc0 = base[(base.repeat == repeat) & (base.model == name)]["importance"].iloc[0]
            for k in KS:
                top = ranking[name][:k]
                rand = list(rng.choice([c for c in cols if c not in top], size=k, replace=False))
                for kind, removed in [("top", top), ("random", rand)]:
                    keep = [c for c in cols if c not in removed]
                    model = make_models(keep, [c for c in num if c in keep], [c for c in cat if c in keep],
                                        sparse_logreg=False)[name]
                    auc = I.fit_auc(model, keep, Xtr, ytr, Xte, yte)
                    rows.append(dict(repeat=repeat, model=name, k=k, removed_kind=kind, removed=";".join(removed),
                                     auroc_full=auc0, auroc_after=auc, drop=auc0 - auc))
            print(f"  repeat {repeat} {name} done, {(time.time() - start) / 60:.1f} min", flush=True)
        pd.DataFrame(rows).to_csv(TRUTH, mode="a", header=not TRUTH.exists(), index=False)
        print(f"repeat {repeat} saved", flush=True)


def truth_stats():
    tc = pd.read_csv(TRUTH)
    rows = []
    for mo in MODELS:
        for k in KS:
            g = tc[(tc.model == mo) & (tc.k == k)]
            top = g[g.removed_kind == "top"].sort_values("repeat")["drop"].values
            rnd = g[g.removed_kind == "random"].sort_values("repeat")["drop"].values
            rows.append(dict(model=mo, k=k, top_mean=top.mean(), top_ci=t_halfwidth(top),
                             random_mean=rnd.mean(), random_ci=t_halfwidth(rnd),
                             ratio=top.mean() / rnd.mean() if rnd.mean() > 0 else np.nan,
                             top_bigger_in=f"{(top > rnd).sum()}/{len(top)}",
                             wilcoxon_p=wilcoxon(top, rnd, alternative="greater").pvalue,
                             removed_top=g[g.removed_kind == "top"]["removed"].iloc[0]))
    R = pd.DataFrame(rows); R["holm_p"] = holm(R["wilcoxon_p"].values)
    R.to_csv(EXP2 / "truth_check_summary.csv", index=False)
    print(R.drop(columns="removed_top").round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "analyze", "figures", "truth", "truth-stats", "all"])
    a = ap.parse_args()
    if a.step == "run": run()
    if a.step in ("analyze", "all"): analyze()
    if a.step in ("figures", "all"): figures()
    if a.step == "truth": truth()
    if a.step in ("truth-stats", "all"): truth_stats()
