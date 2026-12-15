"""Statistics used in Experiments 1, 2 and 3.

Friedman ANOVA + paired Wilcoxon, the Holm family of corrections, effect sizes,
confidence intervals (20-block t-interval and Nadeau-Bengio), eta squared.
Each function works on plain numpy arrays: a (blocks x models) matrix or a vector of paired differences.
"""
import itertools

import numpy as np
from scipy import stats
from scipy.stats import rankdata

# ---------------------------------------------------------------- multiple-comparison corrections

def holm(p):
    """Holm step-down: multipliers m, m-1, ..., 1."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    a = np.minimum(1, (m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum(1, np.maximum.accumulate(a)); return out


def hochberg(p):
    """Hochberg step-up: same multipliers as Holm, read from the largest p down."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    a = np.minimum(1, (m - np.arange(m)) * p[o])
    out = np.empty(m); out[o] = np.minimum.accumulate(a[::-1])[::-1]; return out


def finner(p):
    """Finner step-down: 1 - (1 - p)^(m / i)."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    a = 1 - (1 - p[o]) ** (m / (np.arange(m) + 1))
    out = np.empty(m); out[o] = np.minimum(1, np.maximum.accumulate(a)); return out


def shaffer(p, mult=(6, 3, 3, 3, 2, 1)):
    """Shaffer static procedure for all 6 pairs of 4 groups."""
    p = np.asarray(p, float); o = np.argsort(p); a = np.array(mult) * p[o]
    out = np.empty(len(p)); out[o] = np.minimum(1, np.maximum.accumulate(a)); return out


def hommel(p):
    """Hommel, same algorithm as R's p.adjust(method = "hommel")."""
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); ps = p[o]; i = np.arange(1, n + 1)
    q = np.full(n, np.min(n * ps / i)); pa = q.copy()
    for m in range(n - 1, 1, -1):
        i1 = np.arange(0, n - m + 1); i2 = np.arange(n - m + 1, n)
        q1 = np.min(m * ps[i2] / np.arange(2, m + 1))
        q[i1] = np.minimum(m * ps[i1], q1)
        q[i2] = q[n - m]
        pa = np.maximum(pa, q)
    res = np.maximum(pa, ps); out = np.empty(n); out[o] = res; return out


# all sets of pair-hypotheses that can be true together, for the 6 pairs of 4 models
# (pair order: itertools.combinations of the 4 models)
EXHAUSTIVE_4 = [(0,), (1,), (2,), (3,), (4,), (5,), (0, 5), (1, 4), (2, 3),
                (0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5), (0, 1, 2, 3, 4, 5)]


def bergmann_hommel(p):
    """Bergmann-Hommel for all pairs of 4 groups."""
    adj = np.zeros(len(p))
    for I in EXHAUSTIVE_4:
        v = min(1, len(I) * min(p[i] for i in I))
        for i in I:
            adj[i] = max(adj[i], v)
    return adj


CORRECTIONS = {"holm": holm, "hochberg": hochberg, "hommel": hommel, "finner": finner,
               "shaffer": shaffer, "bergmann_hommel": bergmann_hommel}

# ---------------------------------------------------------------- tests

def friedman_wilcoxon(M, names):
    """Friedman ANOVA on a (blocks x models) matrix, then paired Wilcoxon for every pair with Holm.
    Returns a dict ready to become one table row."""
    chi2, p_fr = stats.friedmanchisquare(*M.T)
    pairs = list(itertools.combinations(range(len(names)), 2))
    raw = [stats.wilcoxon(M[:, a], M[:, b]).pvalue for a, b in pairs]
    adj = holm(raw)
    row = {"friedman_chi2": chi2, "friedman_p": p_fr}
    for (a, b), r_, h in zip(pairs, raw, adj):
        row[f"{names[a]}-{names[b]} raw"] = r_
        row[f"{names[a]}-{names[b]} holm"] = h
    return row


def assumption_checks(M, names):
    """Shapiro-Wilk per model and Levene across models (why rank-based tests were used)."""
    row = {f"shapiro_{n}": stats.shapiro(M[:, i]).pvalue for i, n in enumerate(names)}
    row["levene"] = stats.levene(*M.T).pvalue
    return row

# ---------------------------------------------------------------- effect sizes

def kendalls_w(M):
    """Kendall's W of a (blocks x models) matrix = Friedman effect size (0 to 1)."""
    ranks = np.apply_along_axis(rankdata, 1, M)
    n, k = M.shape
    S = ((ranks.sum(axis=0) - n * (k + 1) / 2) ** 2).sum()
    return 12 * S / (n ** 2 * (k ** 3 - k))


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation of paired differences d."""
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def wilcoxon_r(d):
    """Wilcoxon effect size r = Z / sqrt(N) for paired differences d (N = number of pairs).
    Z from the normal approximation of the signed-rank statistic, with tie correction;
    zero differences are dropped, as in the Wilcoxon test. Sign: positive = first better.
    0.1 small, 0.3 medium, 0.5 large."""
    d = np.asarray(d, float)
    N = len(d)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0
    r = rankdata(np.abs(d))
    t_plus = r[d > 0].sum()
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (counts ** 3 - counts).sum() / 48
    z = (t_plus - n * (n + 1) / 4) / np.sqrt(var)
    return z / np.sqrt(N)


def eta_squared(X):
    """Eta squared and partial eta squared of a one-way repeated-measures ANOVA on a (blocks x conditions) matrix."""
    ssm, ssb, sse, sst = anova_parts(np.asarray(X, float))
    return float(ssm / sst), float(ssm / (ssm + sse))


def boot_ci_mean(d, rng, B=10000):
    """Percentile bootstrap 95% CI of the mean of d."""
    idx = rng.integers(0, len(d), size=(B, len(d)))
    vals = np.array([d[i].mean() for i in idx])
    return np.percentile(vals, [2.5, 97.5])


def pair_effects(d, rng):
    """All effect sizes for one vector of paired differences (positive = first model better)."""
    lo, hi = boot_ci_mean(d, rng)
    sd = d.std(ddof=1)
    return {"mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
            "cohens_d_paired": d.mean() / sd if sd > 0 else np.nan,
            "rank_biserial": rank_biserial(d), "wilcoxon_r": wilcoxon_r(d), "wins_of_20": int((d > 0).sum())}

# ---------------------------------------------------------------- confidence intervals

def intervals(x, R=20, K=5):
    """x = the R*K fold scores (ordered by repeat, then fold) or paired differences.
    Returns mean, the 20-block t half-width, and the Nadeau-Bengio corrected half-width."""
    n = R * K; ratio = 1 / (K - 1)                     # test size / train size
    mean = x.mean()
    blocks = x.reshape(R, K).mean(axis=1)
    se_naive = blocks.std(ddof=1) / np.sqrt(R)
    se_nb = np.sqrt((1 / n + ratio) * x.var(ddof=1))
    return mean, stats.t.ppf(0.975, R - 1) * se_naive, stats.t.ppf(0.975, n - 1) * se_nb


def t_halfwidth(v):
    """Half-width of the 95% t-interval of the mean of v."""
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

# ---------------------------------------------------------------- eta squared

def anova_parts(X):
    """Sums of squares of a one-way repeated-measures ANOVA on (..., blocks, models)."""
    N, k = X.shape[-2], X.shape[-1]
    g = X.mean(axis=(-2, -1), keepdims=True)
    ss_model = N * ((X.mean(axis=-2, keepdims=True) - g) ** 2).sum(axis=-1).squeeze(-1)
    ss_blocks = k * ((X.mean(axis=-1, keepdims=True) - g) ** 2).sum(axis=-2).squeeze(-1)
    ss_total = ((X - g) ** 2).sum(axis=(-2, -1))
    ss_error = ss_total - ss_model - ss_blocks
    return ss_model, ss_blocks, ss_error, ss_total
