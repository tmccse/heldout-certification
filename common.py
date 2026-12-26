"""Functions shared by the notebooks. Load them with  %run -i common.py

They run in the namespace of the notebook and read its settings (RHO0, QTL, PANEL, ...), which are fixed in Cell 1 of each notebook.
For the certificate alone, use certificate.py: it has no such dependence."""
import datetime, hashlib, io, pickle, tarfile, time, warnings
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import beta, binom, rankdata, t as tdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# ---------- Class slices, worst case, scores
def slices(ys):
    o = np.argsort(ys, kind="stable"); c, i, n = np.unique(ys[o], return_index=True, return_counts=True)
    return o, {k: slice(a, a + b) for k, a, b in zip(c, i, n)}

def worst_case(D, SL, k, refs, conf=None):
    """D: features x samples. Count of k's samples above each reference type's threshold (minimum over types) and the
    smallest mean margin. Threshold: the QTL order statistic, or with conf its upper confidence bound."""
    Fk = D[:, SL[k]]; x = np.full(len(D), Fk.shape[1]); m = np.full(len(D), np.inf); mu = Fk.mean(1)
    for j in refs:
        A = D[:, SL[j]]; n = A.shape[1]
        i = min(n - 1, int(binom.ppf(conf, n, QTL)) if conf else int(np.ceil(QTL * n)) - 1)
        thr = np.partition(A, i, axis=1)[:, i]
        x = np.minimum(x, (Fk > thr[:, None]).sum(1)); m = np.minimum(m, mu - thr)
    return x, m

def rank_score(x, m): return x + 0.999 * (0.5 + 0.5 * np.tanh(m / 2))

def min_auc(D, SL, k, refs):
    Fk = D[:, SL[k]]; rk = rankdata(Fk, axis=1); a = np.full(len(D), np.inf)
    for j in refs:
        A = D[:, SL[j]]; r = rankdata(np.concatenate([Fk, A], 1), axis=1)[:, :Fk.shape[1]]
        a = np.minimum(a, ((r - rk) / A.shape[1]).mean(1))
    return a

def tuple_matrix(Z, tups):
    return np.stack([Z[list(u)].mean(0) - (Z[list(d)].mean(0) if d else 0) for u, d in tups])

def tmat(Z, tups):
    """Mean of ups minus mean of downs; either side may be empty (single genes)."""
    return np.stack([(Z[list(u)].mean(0) if u else 0) - (Z[list(d)].mean(0) if d else 0) for u, d in tups])

def feats(Z, T): return np.column_stack([(Z[:, list(u)].mean(1) if u else 0) - (Z[:, list(d)].mean(1) if d else 0) for u, d in T])

def welch(a, b):
    se = a[1] + b[1] + 1e-12; t = (a[0] - b[0]) / np.sqrt(se)
    return t, 2 * tdist.sf(np.abs(t), se ** 2 / (a[1] ** 2 / (a[2] - 1) + b[1] ** 2 / (b[2] - 1) + 1e-30))

def mv(A): return A.mean(1), A.var(1, ddof=1) / A.shape[1], A.shape[1]

def bh(p, q):
    keep = np.zeros(len(p), bool)
    if len(p):
        o = np.argsort(p); ok = p[o] <= q * np.arange(1, len(p) + 1) / len(p)
        if ok.any(): keep[o[:np.max(np.where(ok)[0]) + 1]] = True
    return keep

def greedy_panel(tups, order, n):
    used, pick = set(), []
    for i in order:
        if len(pick) >= n: break
        g = set(tups[i][0]) | set(tups[i][1])
        if g & used: continue
        pick.append(int(i)); used |= g
    return pick


# ---------- Filters and candidate genes
def low_outlier(values, k=3.0):
    v = np.log10(values.astype(float) + 1)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return v < med - k * mad if mad > 0 else np.zeros(len(v), bool)

def within_type_r(Xs, ys, ld):
    q = ld.astype(np.float64).copy(); num = np.zeros(Xs.shape[1]); sx = np.zeros(Xs.shape[1])
    for c in np.unique(ys):
        m = ys == c; Z = Xs[m].astype(np.float64); Z -= Z.mean(0); q[m] -= q[m].mean()
        num += q[m] @ Z; sx += (Z ** 2).sum(0)
    return num / (np.sqrt(sx * (q ** 2).sum()) + 1e-12)

def anova_pool(R, expressed):
    F = np.nan_to_num(f_classif(X[np.ix_(R, expressed)], y[R])[0])
    sizes = pd.Series(GCAT[expressed]).value_counts()
    quota = np.maximum((sizes / sizes.sum() * PREFILTER).round().astype(int), MIN_PER_CAT)
    chosen = []
    for c, qn in quota.items():
        inc = np.where(GCAT[expressed] == c)[0]; chosen += list(expressed[inc[np.argsort(F[inc])[::-1][:qn]]])
    chosen = np.array(sorted(chosen)); return chosen[GCAT[chosen] == "mRNA"]

def candidates(Z, SL, k, refs, neigh=()):
    """Up and down candidate genes (row indices of Z) for type k, by Welch t against each other type."""
    mv = {j: (Z[:, s].mean(1), Z[:, s].var(1, ddof=1) / (s.stop - s.start)) for j, s in SL.items()}
    vu, vd, tm = np.zeros(len(Z)), np.zeros(len(Z)), np.zeros(len(Z)); xu, xd = [], []
    for j in refs:
        t = (mv[k][0] - mv[j][0]) / np.sqrt(mv[k][1] + mv[j][1] + 1e-12); o = np.argsort(-t)
        vu[o[:T_PER_TYPE]] += 1; vd[o[::-1][:T_PER_TYPE]] += 1; tm = np.maximum(tm, np.abs(t))
        if j in neigh: xu += list(o[:T_NEIGH]); xd += list(o[::-1][:T_NEIGH])
    up = np.lexsort((-tm, -vu))[:N_UP]; up = list(up[vu[up] > 0])
    dn = np.lexsort((-tm, -vd))[:N_DOWN]; dn = list(dn[vd[dn] > 0])
    up = list(dict.fromkeys(up + xu)); s = set(up)
    return up, [g for g in dict.fromkeys(dn + xd) if g not in s]


# ---------- The search of CertTuple
def search(Z, SL, k, refs, up, dn, n_seeds):
    """Best pairs, extended greedily to triples and quadruples. Returns {tuple: score}; tuples are (ups, downs), sorted."""
    if not up or not dn: return {}
    dn_a = np.array(dn); sc, pr = [], []
    for s in range(0, len(up), 10):
        a = up[s:s + 10]
        D = (Z[a][:, None, :] - Z[dn_a][None]).reshape(-1, Z.shape[1])
        sc.append(rank_score(*worst_case(D, SL, k, refs))); pr += [((int(i),), (int(j),)) for i in a for j in dn]
    sc = np.concatenate(sc); top = np.argsort(-sc, kind="stable")[:n_seeds]
    found = {pr[i]: float(sc[i]) for i in top}; level = list(found)
    for size in (3, 4):
        nxt = {}
        for u, d in level:
            U, V = Z[list(u)].sum(0), Z[list(d)].sum(0); opts, Ds = [], []
            if len(u) == 1:
                g = [i for i in up if i not in u and i not in d]
                if g: Ds.append((U + Z[g]) / 2 - V / len(d)); opts += [(tuple(sorted((*u, int(i)))), d) for i in g]
            if len(d) == 1:
                g = [i for i in dn if i not in u and i not in d]
                if g: Ds.append(U / len(u) - (V + Z[g]) / 2); opts += [(u, tuple(sorted((*d, int(i))))) for i in g]
            if not opts: continue
            s_ = rank_score(*worst_case(np.concatenate(Ds), SL, k, refs)); b = int(np.argmax(s_)); nxt[opts[b]] = float(s_[b])
        found.update(nxt); level = list(nxt)
    return found

def search_up_only(Z, SL, k, refs, up):
    """Comparison without contrast: single up genes, extended greedily to means of 2-4 up genes."""
    level = [((int(i),), ()) for i in up]
    if not level: return {}
    found = dict(zip(level, map(float, rank_score(*worst_case(tuple_matrix(Z, level), SL, k, refs)))))
    for size in (2, 3, 4):
        nxt = {}
        for u, d in level:
            g = [i for i in up if i not in u]
            if not g: continue
            s_ = rank_score(*worst_case((Z[list(u)].sum(0) + Z[g]) / size, SL, k, refs)); b = int(np.argmax(s_))
            nxt[(tuple(sorted((*u, int(g[b])))), ())] = float(s_[b])
        found.update(nxt); level = list(nxt)
    return found


# ---------- Certificate and fit of one class (N16 has its own fit_type for gene data)
def cert_panel(tups, score, ZC, SLC, k, refs):
    """Certificate on the certification half. Returns the panel, all certified tuples and the statistics of every tuple."""
    if not tups: return [], [], None
    D = tmat(ZC, tups); nk = SLC[k].stop - SLC[k].start; x, _ = worst_case(D, SLC, k, refs, REF_CONF)
    lb = np.where(x > 0, beta.ppf(0.05, x, nk - x + 1), 0.0); p = binom.sf(x - 1, nk, RHO0); s = np.asarray(score, float)
    ci = np.where(bh(p, QFDR))[0]; o = ci[np.lexsort((-s[ci], -lb[ci]))]
    return greedy_panel(tups, o, PANEL), [int(i) for i in o], {"D": D, "x": x, "n": nk, "lb": lb, "p": p, "s": s}

def fit_type(k, XT, ys, half, cert, col, pool, wide):
    """Final method and comparators for type k. XT: genes (col) x development tumours."""
    refs = [j for j in CLS if j != k]; oS, SLS = slices(ys[half]); oC, SLC = slices(ys[cert])
    iS, iC = np.where(half)[0][oS], np.where(cert)[0][oC]; out, info = {}, {}
    take = lambda g, c: np.asarray(XT[np.ix_(np.searchsorted(col, g), c)])
    # candidates: ANOVA pool plus the strongest genes against the 3 nearest types
    Zp = take(pool, iS); M = np.stack([Zp[:, SLS[j]].mean(1) for j in CLS]); M = M - M.mean(0)
    r = np.corrcoef(M)[CLS.index(k)]; neigh = [CLS[i] for i in np.argsort(-r) if CLS[i] != k][:N_NEIGH]; sel = set(pool.tolist())
    for j in neigh:
        a, b = take(wide, iS[SLS[k]]), take(wide, iS[SLS[j]])
        t = (a.mean(1) - b.mean(1)) / np.sqrt(a.var(1, ddof=1) / a.shape[1] + b.var(1, ddof=1) / b.shape[1] + 1e-12)
        o = np.argsort(-t); sel |= set(wide[o[:2 * T_NEIGH]].tolist()) | set(wide[o[::-1][:2 * T_NEIGH]].tolist())
    g = np.array(sorted(sel)); ZS, ZC = take(g, iS), take(g, iC); up, dn = candidates(ZS, SLS, k, refs, neigh)
    G = lambda t, g=g: (tuple(int(g[i]) for i in t[0]), tuple(int(g[i]) for i in t[1]))
    T = {t: s for t, s in search(ZS, SLS, k, refs, up, dn, N_SEEDS).items() if len(t[0]) + len(t[1]) <= MAXSIZE}
    tups = list(T); pick, ci, st = cert_panel(tups, list(T.values()), ZC, SLC, k, refs)
    out["final method"] = [G(tups[i]) for i in pick]
    info.update(neigh=neigh, n_tested=len(tups), n_certified=len(ci), n_certification=int(SLC[k].stop - SLC[k].start),
                certified=[{"tuple": G(tups[i]), "prevalence": st["x"][i] / st["n"], "lower_bound": st["lb"][i], "p": st["p"][i]} for i in ci])
    out["no certification"] = [G(tups[i]) for i in greedy_panel(tups, np.lexsort((-st["s"], -st["lb"])), PANEL)] if tups else []
    out["minimum AUC, same size"] = [G(tups[i]) for i in greedy_panel(tups, np.argsort(-min_auc(st["D"], SLC, k, refs), kind="stable"), len(pick))] if tups else []
    rest = np.ones(ZS.shape[1], bool); rest[SLS[k]] = False; isup = ZS[:, SLS[k]].mean(1) >= ZS[:, rest].mean(1)
    s1 = [((i,), ()) if isup[i] else ((), (i,)) for i in range(len(g))]; pick, c1, _ = cert_panel(s1, np.zeros(len(s1)), ZC, SLC, k, refs)
    out["certified single genes"] = [G(s1[i]) for i in pick]; info["single_certified"] = [G(s1[i]) for i in c1]
    U = search_up_only(ZS, SLS, k, refs, up); u = list(U); out["up genes only"] = [G(u[i]) for i in cert_panel(u, list(U.values()), ZC, SLC, k, refs)[0]]
    # comparators with their own search over all expressed genes that pass the filters
    Gw = lambda t: G(t, wide); o_, SL = slices(ys); Z = take(wide, o_); rest = np.ones(Z.shape[1], bool); rest[SL[k]] = False
    one = lambda i, u_: ((int(i),), ()) if u_ else ((), (int(i),)); mk = mv(Z[:, SL[k]]); t, p = welch(mk, mv(Z[:, rest])); fc = mk[0] - Z[:, rest].mean(1)
    c = np.where(bh(p, QFDR) & (np.abs(fc) >= FC_MIN))[0]; out["DE, one-vs-rest"] = [Gw(one(i, fc[i] > 0)) for i in c[np.argsort(-np.abs(t[c]))][:PANEL]]
    W = {j: mv(Z[:, SL[j]]) for j in refs}; pm = np.max([welch(mk, W[j])[1] for j in refs], 0); D = np.stack([mk[0] - W[j][0] for j in refs])
    upm, dnm = D.min(0) >= FC_MIN, D.max(0) <= -FC_MIN; c = np.where(bh(pm, QFDR) & (upm | dnm))[0]; m = np.abs(D).min(0)
    out["DE, against every type"] = [Gw(one(i, upm[i])) for i in c[np.argsort(-m[c])][:PANEL]]
    ot = np.argsort(-t); Ug, Lg = ot[:N_UP], ot[::-1][:N_DOWN]; ks = np.zeros((len(Ug), len(Lg)))
    for a in range(len(Ug)): w = Z[Ug[a]] > Z[Lg]; ks[a] = w[:, SL[k]].mean(1) - w[:, rest].mean(1)
    pr = [((int(a),), (int(b),)) for a in Ug for b in Lg]; out["k-TSP (own search)"] = [Gw(pr[i]) for i in greedy_panel(pr, np.argsort(-ks.ravel(), kind="stable"), PANEL)]
    def two(c_):
        oo, S2 = slices(np.where(ys[c_] == k, "a_k", "b_rest")); return take(wide, c_[oo]), S2
    Z1, S1 = two(np.where(half)[0]); Z2, S2 = two(np.where(cert)[0]); o1 = np.argsort(-welch(mv(Z1[:, S1["a_k"]]), mv(Z1[:, S1["b_rest"]]))[0])
    T2 = search(Z1, S1, "a_k", ["b_rest"], [int(i) for i in o1[:N_UP]], [int(i) for i in o1[::-1][:N_DOWN]], N_SEEDS); t2 = list(T2)
    out["our pipeline, others pooled"] = [Gw(t2[i]) for i in cert_panel(t2, list(T2.values()), Z2, S2, "a_k", ["b_rest"])[0]]
    return {"sets": out, **info}


# ---------- Comparison methods
def L1(C): return LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=300, random_state=0)

def lasso_one(n, k, Z, yy, seed):
    f = OUT / "lasso" / f"{n}_{k}.npy"
    if f.exists(): return n, k, np.load(f)
    warnings.filterwarnings("ignore"); b = (yy == k).astype(int); S = StandardScaler().fit_transform(Z); C = 1.0
    for c in np.logspace(-3, 0, 25):
        if (L1(c).fit(S, b).coef_[0] != 0).sum() >= Q_TARGET: C = c; break
    rng = np.random.default_rng(seed); fr = np.zeros(Z.shape[1]); gr = [np.where(yy == c)[0] for c in np.unique(yy)]
    for _ in range(B_PAIRS):
        p = [rng.permutation(g) for g in gr]
        for h in (np.concatenate([q[:len(q) // 2] for q in p]), np.concatenate([q[len(q) // 2:2 * (len(q) // 2)] for q in p])):
            fr += L1(C).fit(StandardScaler().fit_transform(Z[h]), b[h]).coef_[0] != 0
    fr /= 2 * B_PAIRS; np.save(f, fr); return n, k, fr

def boruta_one(n, k, Z, yy, seed):
    f = OUT / "boruta" / f"{n}_{k}.npz"
    if not f.exists():
        warnings.filterwarnings("ignore"); b = BorutaPy(RandomForestClassifier(class_weight="balanced", max_depth=None, n_jobs=1), n_estimators=N_TREES, max_iter=MAX_ITER, random_state=seed)
        b.fit(Z, (yy == k).astype(int)); H = np.asarray(b.importance_history_, float)[1:]; H[:, ~b.support_] = 0
        np.savez(f, support=b.support_, importance=np.nanmedian(H, axis=0))
        with open(OUT / "boruta/progress.log", "a") as fh: fh.write(f"{datetime.datetime.now():%H:%M:%S} {n} {k}: {b.support_.sum()} confirmed\n")
    r = np.load(f); return n, k, r["support"], r["importance"]


# ---------- Outcomes in new samples
def fold_rows(fold):
    tr, va = FOLDS[fold]
    n = pd.Series(y[tr]).value_counts()
    cls_f = sorted(c for c in CLS if n.get(c, 0) >= MIN_TRAIN)
    return tr[np.isin(y[tr], cls_f)], va[np.isin(y[va], cls_f)], cls_f

def replicate(cohorts, fr):
    R = []
    for cn, (Z, ys) in cohorts.items():
        n = pd.Series(ys).value_counts(); refs = sorted(c for c in n.index if n[c] >= MIN_REF)
        for k in fr["classes"]:
            oth = [j for j in refs if j != k]
            if n.get(k, 0) < MIN_TEST or not oth: continue
            idx = np.where(np.isin(ys, oth + [k]))[0]; o, SL = slices(ys[idx]); Zk = Z[idx[o]]
            for m in METHODS:
                T = fr["model"][k]["sets"][m]
                if not T: continue
                F = feats(Zk, T).T; Fk = F[:, SL[k]]; P = np.stack([(Fk > np.quantile(F[:, SL[j]], QTL, axis=1)[:, None]).mean(1) for j in oth])
                cut = fr["cutoffs"][(k, m)][:, None]; fp = np.stack([(F[:, SL[j]] > cut).mean(1) for j in oth])
                R.append(pd.DataFrame({"cohort": cn, "type": k, "n": int(n[k]), "references": len(oth), "method": m, "rank": range(1, len(T) + 1), "size": [len(u) + len(d) for u, d in T],
                                       "prevalence": P.min(0), "hardest": [oth[i] for i in P.argmin(0)], "min_auc": min_auc(F, SL, k, oth),
                                       "cut_sensitivity": (Fk > cut).mean(1), "cut_worst_fpr": fp.max(0)}))
    R = pd.concat(R, ignore_index=True); R["rep_prev"], R["rep_auc"] = R["prevalence"] >= RHO0, R["min_auc"] >= AUC_OUT
    R["rep_cut"] = (R["cut_sensitivity"] >= RHO0) & (R["cut_worst_fpr"] <= FPR_OUT); return R

def classify(cohorts, fr):
    C, Q = [], []
    for cn, (Z, ys) in cohorts.items():
        n = pd.Series(ys).value_counts(); ev = [k for k in fr["classes"] if n.get(k, 0) >= MIN_TEST]; w = np.isin(ys, ev)
        for m in METHODS:
            if fr["classifiers"][m] is None: continue
            pred = fr["classifiers"][m].predict(feats(Z[w], fr["union"][m])); rec = recall_score(ys[w], pred, labels=ev, average=None, zero_division=0)
            C.append({"cohort": cn, "method": m, "types": len(ev), "features": len(fr["union"][m]), "bacc": rec.mean(), "accuracy": (pred == ys[w]).mean()})
            Q += [{"cohort": cn, "method": m, "type": k, "recall": v} for k, v in zip(ev, rec)]
    return pd.DataFrame(C), pd.DataFrame(Q)

def table(R):
    return R.groupby("method").agg(types=("type", "nunique"), features=("rep_prev", "size"), replication=("rep_prev", "mean"), auc80=("rep_auc", "mean"),
                                   fixed_cut=("rep_cut", "mean"), median_prevalence=("prevalence", "median")).reindex([m for m in METHODS if m in set(R["method"])])

def ci_share(a, o="rep_prev"):
    t = a.groupby("type")[o].agg(["sum", "size"]).to_numpy(float); i = np.random.default_rng(SEED).integers(0, len(t), (B_BOOT, len(t)))
    return np.percentile(t[i, 0].sum(1) / t[i, 1].sum(1), [2.5, 97.5])

def boot(a, b, o):
    """Difference in the share of replicating features, a minus b, resampling types."""
    ta, tb = (d.groupby("type")[o].agg(["sum", "size"]) for d in (a, b)); ks = ta.index.union(tb.index); ta, tb = (t.reindex(ks).fillna(0).to_numpy(float) for t in (ta, tb))
    i = np.random.default_rng(SEED).integers(0, len(ks), (B_BOOT, len(ks))); sh = lambda t: t[i, 0].sum(1) / np.where(t[i, 1].sum(1) > 0, t[i, 1].sum(1), np.nan)
    d = sh(ta) - sh(tb); return a[o].mean() - b[o].mean(), *np.nanpercentile(d, [2.5, 97.5])

def matched(R):
    """Every comparator cut to the final panel's size, in the types where both have a panel. One pair of data sets per comparator."""
    fin = R[R["method"] == "final method"]; sz = fin.groupby(["cohort", "type"]).size().rename("nf"); out = {}
    for m in METHODS[1:]:
        c = R[R["method"] == m].join(sz, on=["cohort", "type"]); c = c[c["rank"] <= c["nf"]]; both = c[["cohort", "type"]].drop_duplicates()
        out[m] = (fin.merge(both, on=["cohort", "type"]), c)
    return out

def comparisons(R, cn):
    r = R[R["cohort"] == cn]; f = r[r["method"] == "final method"]; mt = matched(r); out = []
    for m in METHODS[1:]:
        c = r[r["method"] == m]
        if len(c) == 0: continue
        for lab, (a, b) in {"all types": (f, c), "same types, same size": mt[m]}.items():
            if len(a) == 0 or len(b) == 0: continue
            for o in OUTC: d, lo, hi = boot(a, b, o); out.append({"cohort": cn, "comparator": m, "set": lab, "outcome": o, "types": b["type"].nunique(), "final": a[o].mean(), "other": b[o].mean(), "difference": d, "low": lo, "high": hi})
    return pd.DataFrame(out)

def validated(F, I):
    good = F.dropna(subset=["hp"]).groupby(["class", "fold"])["rep_prev"].mean().ge(0.5); out = set()
    for k, d in I[I["tested"]].groupby("class"):
        if sum(bool(good.get((k, f), False)) for f in d["fold"]) >= np.ceil(len(d) / 2): out.add(k)
    return out

def jac(F):
    G = genesets(F); out = {}
    for k in CLS:
        s = [G[(k, f)] for f in range(N_SITE_FOLDS) if (k, f) in G]
        if len(s) > 1: out[k] = np.mean([len(a & b) / len(a | b) for a, b in combinations(s, 2)])
    return pd.Series(out, dtype=float)

def genesets(F): return {(k, f): {g for u, d in t["tup"] for g in (*u, *d)} for (k, f), t in F.groupby(["class", "fold"])}

def summary(F, I):
    t = F.dropna(subset=["hp"]); v = validated(F, I)
    return {"types_with_panel": I.loc[I["panel"] > 0, "class"].nunique(), "validated_types": len(v), "of_the_12": len(v & set(NO_PAIR)), "features_tested": len(t),
            "replication_prev": t["rep_prev"].mean(), "replication_auc80": t["rep_auc"].mean(), "mean_size": F["size"].mean(), "jaccard": jac(F).mean()}

def cohort(xp, s, keep): i = np.where(keep)[0]; return np.asarray(np.load(xp, mmap_mode="r")[i], dtype=np.float32), s.loc[i, "label"].to_numpy().astype(str)

def load(p, s):
    b = p.read_bytes(); assert hashlib.sha256(b).hexdigest() == s.read_text().strip(), f"{p} changed after freezing"; return pickle.loads(b)


# ---------- GDC downloads
def unpack(ids, body):
    if len(ids) == 1: out = {ids[0]: body}
    else:
        out = {}
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
            for m in tar.getmembers():
                if m.isfile() and m.name.endswith(".tsv"): out[m.name.split("/")[0]] = tar.extractfile(m).read()
    for fid, raw in out.items():
        if hashlib.md5(raw).hexdigest() != MD5[fid]: raise IOError(f"MD5 mismatch for {fid}")
    if set(out) != set(ids): raise IOError(f"{len(set(ids) - set(out))} files missing from archive")
    return out

def download(ids):
    with requests.post(f"{GDC}/data", json={"ids": list(ids)}, headers={"Content-Type": "application/json"},
                       timeout=TIMEOUT, stream=True) as r:
        r.raise_for_status(); body = b"".join(r.iter_content(chunk_size=1 << 20))
        exp = r.headers.get("Content-Length")
        if exp is not None and len(body) != int(exp): raise IOError(f"truncated download: {len(body)} of {exp} bytes")
    return body

def fetch_batch(ids, retries=3):
    ids = list(ids)
    for a in range(retries):
        try: return unpack(ids, download(ids))
        except BROKEN as e:
            print(f"  batch of {len(ids)} failed ({type(e).__name__}: {e}); retry in {20 * (a + 1)}s"); time.sleep(20 * (a + 1))
    if len(ids) == 1: raise RuntimeError(f"file {ids[0]} failed after {retries} tries")
    out = {}
    for fid in ids: out.update(fetch_batch([fid], retries + 2))
    return out

def parse(raw):
    d = pd.read_csv(io.BytesIO(raw), sep="\t", comment="#")
    d = d[d["gene_id"].str.startswith("ENSG")].set_index("gene_id")
    tpm = d["tpm_unstranded"].reindex(genes.index)
    if tpm.isna().any(): raise ValueError("gene IDs differ from data/processed/genes.csv")
    return np.log2(tpm.to_numpy(np.float32) + 1), int(d["unstranded"].sum()), int((tpm > DETECT_TPM).sum())


# ---------- Which classes can be separated at all?
def separability(X, y, folds, trees=300):
    """Share of each class above the 95th percentile of every other class, on the score of a random forest with all features (held-out rows only)."""
    C = sorted(set(y)); P = np.full((len(y), len(C)), np.nan); n = pd.Series(y).value_counts(); R = []
    for tr, va in folds:
        m = RandomForestClassifier(trees, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=N_JOBS, random_state=SEED).fit(X[tr], y[tr]); P[va] = 0
        P[np.ix_(va, [C.index(k) for k in m.classes_])] = m.predict_proba(X[va])
    assert not np.isnan(P).any(), "some samples are in no held-out fold"; hat = np.array(C)[P.argmax(1)]
    for i, k in enumerate(C):
        w = {j: (P[y == k, i] > np.quantile(P[y == j, i], QTL)).mean() for j in C if j != k and n[j] >= MIN_REF}; h = min(w, key=w.get)
        R.append({"class": k, "separability": w[h], "hardest": h, "recall": (hat[y == k] == k).mean()})
    return pd.DataFrame(R).set_index("class")
