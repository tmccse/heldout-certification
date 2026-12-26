"""Held-out certification of class-identifying features.

The certificate can follow any selection method. Select candidate features on one half of the samples
(the screening half) and call `certify` with their values in the other half (the certification half).

    from certificate import split_halves, certify
    screen = split_halves(y, seed=2026)                     # True = screening half, within each class
    ...                                                     # choose and rank candidates on X[screen] only
    result = certify(F[~screen], y[~screen], target="LUAD", groups=genes_of_each_feature)
    result.panel                                            # column numbers of the reported features; empty = abstain

Each column of F is one feature, high in the target class. For a feature that is low, pass its negative.
Columns must be in the order of the selection method, best first: this order breaks ties.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import beta, binom, nct, norm


@dataclass
class Certificate:
    panel: list               # reported features (columns), best first
    certified: np.ndarray     # all features that pass, best first
    prevalence: np.ndarray    # share of the target class beyond the threshold of every other class
    lower_bound: np.ndarray   # one-sided 95% Clopper-Pearson bound of the prevalence
    p_value: np.ndarray
    hardest_class: np.ndarray # the class that decides the count


def split_halves(y, seed=0):
    """Random 50/50 split within each class. Returns a mask, True = screening half."""
    y = np.asarray(y); rng = np.random.default_rng(seed); half = np.zeros(len(y), bool)
    for c in np.unique(y):
        i = np.where(y == c)[0]; half[rng.permutation(i)[:len(i) // 2]] = True
    return half


def thresholds(A, quantile=0.95, confidence=0.90, tolerance=False):
    """Upper confidence bound for a quantile of each column of A (samples x features).

    The bound is an order statistic. In a class too small for the chosen confidence it is the largest value;
    with tolerance=True it is then the larger of that value and the normal upper tolerance bound."""
    n = len(A); i = min(n - 1, int(binom.ppf(confidence, n, quantile))); t = np.partition(A, i, axis=0)[i]
    if tolerance and 1 - quantile ** n < confidence:
        g = nct.ppf(confidence, n - 1, norm.ppf(quantile) * np.sqrt(n)) / np.sqrt(n)
        t = np.maximum(t, A.mean(0) + g * A.std(0, ddof=1))
    return t


def benjamini_hochberg(p, q):
    p = np.asarray(p); keep = np.zeros(len(p), bool); o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, len(p) + 1) / len(p))[0]
    if len(ok): keep[o[:ok[-1] + 1]] = True
    return keep


def certify(F, y, target, groups=None, rho0=0.4, q=0.05, quantile=0.95, confidence=0.90, tolerance=False, max_panel=8):
    """Certify candidate features of one class on samples that were not used to choose them.

    F        samples x features, certification half only
    y        class of each sample
    target   the class that the features should identify
    groups   for each feature, the variables it uses; the panel uses each variable once (None = no restriction)
    rho0     required share of the class; confidence=0.95 with tolerance=True is advised when other classes are small
    """
    F, y = np.asarray(F), np.asarray(y); k = y == target; others = [c for c in np.unique(y) if c != target]
    if F.ndim != 2 or len(F) != len(y): raise ValueError("F must be samples x features, with one label per sample")
    if not k.any() or not others: raise ValueError("needs samples of the target class and of at least one other class")
    if F.shape[1] == 0: e = np.array([]); return Certificate([], e.astype(int), e, e, e, e)
    if not np.isfinite(F).all(): raise ValueError("F contains missing or infinite values")
    n = int(k.sum()); counts = np.stack([(F[k] > thresholds(F[y == c], quantile, confidence, tolerance)).sum(0) for c in others])
    x = counts.min(0); p = binom.sf(x - 1, n, rho0)
    lb = np.where(x > 0, beta.ppf(0.05, np.maximum(x, 1), n - x + 1), 0.0)
    c = np.where(benjamini_hochberg(p, q))[0]; c = c[np.lexsort((c, -lb[c]))]
    panel, used = [], set()
    for i in c:
        g = {i} if groups is None else set(groups[i])
        if len(panel) < max_panel and not g & used: panel.append(int(i)); used |= g
    return Certificate(panel, c, x / n, lb, p, np.array(others)[counts.argmin(0)])
