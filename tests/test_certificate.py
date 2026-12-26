"""Run from the top folder:  python -m pytest tests   (or: python tests/test_certificate.py)

Checks certificate.py against the code that produced the published results (common.py)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from certificate import certify, split_halves


def published():
    ns = dict(QTL=0.95, REF_CONF=0.9, RHO0=0.4, QFDR=0.05, PANEL=8)
    exec((ROOT / "common.py").read_text(encoding="utf-8"), ns); return ns


def data(seed, sizes=(80, 60, 25, 200, 14), genes=40):
    r = np.random.default_rng(seed); y = np.repeat([f"c{i}" for i in range(len(sizes))], sizes)
    X = r.normal(0, 1, (len(y), genes)); X[y == "c0", :12] += r.uniform(1, 4, 12); X[y == "c1", 5:9] += 1.5
    return X[(o := r.permutation(len(y)))], y[o]


def test_same_as_published():
    ns = published(); seen = 0
    for seed in range(40):
        X, y = data(seed); r = np.random.default_rng(seed)
        tups = list(dict.fromkeys(((int(a),), (int(b),)) for a, b in zip(r.integers(0, 14, 60), r.integers(14, 40, 60))))
        o, SL = ns["slices"](y); refs = [c for c in np.unique(y) if c != "c0"]
        panel, cert, st = ns["cert_panel"](tups, -np.arange(len(tups)), X[o].T, SL, "c0", refs)
        F = np.column_stack([X[:, u[0]] - X[:, d[0]] for u, d in tups]); c = certify(F, y, "c0", groups=[u + d for u, d in tups])
        assert c.panel == panel and list(c.certified) == cert
        assert np.allclose(c.lower_bound, st["lb"]) and np.allclose(c.p_value, st["p"]); seen += len(panel) > 0
    assert seen > 20


def test_abstains_and_halves():
    X, y = data(1); h = split_halves(y, 3)
    for c in np.unique(y): assert h[y == c].sum() == (y == c).sum() // 2
    noise = np.random.default_rng(0).normal(size=(len(y), 50)); assert certify(noise, y, "c0").panel == []


def test_stricter_rule_never_certifies_more():
    for seed in range(20):
        X, y = data(seed); a = certify(X, y, "c0"); b = certify(X, y, "c0", confidence=0.95, tolerance=True)
        assert (b.prevalence <= a.prevalence).all() and set(b.certified) <= set(a.certified)


if __name__ == "__main__":
    for f in (test_same_as_published, test_abstains_and_halves, test_stricter_rule_never_certifies_more): f(); print("passed:", f.__name__)
