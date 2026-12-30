"""Metrics and record-level statistics."""

import numpy as np
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

QUANTILES = np.linspace(0.01, 0.99, 197)


def auroc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def confusion(y, d):
    """(TP, TN, FP, FN); a positive decision retains the alarm."""
    y = np.asarray(y) == 1
    return int((d & y).sum()), int((~d & ~y).sum()), int((d & ~y).sum()), int((~d & y).sum())


def challenge_score(y, d):
    """PhysioNet Challenge score: a removed true alarm costs five times a retained false alarm."""
    tp, tn, fp, fn = confusion(y, d)
    return 100 * (tp + tn) / max(tp + tn + fp + 5 * fn, 1)


def select_threshold(y, p):
    """Threshold with the highest Challenge score among 197 quantiles of the predictions."""
    grid = np.quantile(p, QUANTILES)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    fn, tn = np.searchsorted(pos, grid, "left"), np.searchsorted(neg, grid, "left")
    tp, fp = len(pos) - fn, len(neg) - tn
    return float(grid[np.argmax((tp + tn) / (tp + tn + fp + 5 * fn))])


def cross_fitted_decisions(y, p, fold):
    """Development decisions; the threshold of each fold is selected on the other folds."""
    d = np.zeros(len(p), bool)
    for f in np.unique(fold):
        d[fold == f] = p[fold == f] >= select_threshold(y[fold != f], p[fold != f])
    return d


def calibration_error(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    k = np.clip(np.searchsorted(edges, p, "right") - 1, 0, bins - 1)
    return float(sum((k == b).mean() * abs(y[k == b].mean() - p[k == b].mean()) for b in range(bins) if (k == b).any()))


def summary(y, p, d):
    tp, tn, fp, fn = confusion(y, d)
    return dict(auroc=auroc(y, p), auprc=average_precision_score(y, p), challenge_score=challenge_score(y, d),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1), brier=float(np.mean((p - y) ** 2)), ece=calibration_error(y, p),
                tp=tp, fn=fn, tn=tn, fp=fp)


def holm(p):
    """Holm-adjusted p values."""
    p = np.asarray(p, float)
    order, out = np.argsort(p), np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out


def delong_test(y, a, b):
    """Paired DeLong test for two AUROCs. Assumes independent alarms (secondary analysis)."""
    s = np.stack([a, b])
    pos, neg = s[:, y == 1], s[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx, ty = np.stack([rankdata(r) for r in pos]), np.stack([rankdata(r) for r in neg])
    tz = np.stack([rankdata(r) for r in np.concatenate([pos, neg], 1)])
    area = tz[:, :m].sum(1) / m / n - (m + 1) / (2 * n)
    cov = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    var, diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], area[0] - area[1]
    return float(diff), float(2 * stats.norm.sf(abs(diff) / np.sqrt(var))) if var > 0 else 1.0


def mcnemar_test(correct_a, correct_b):
    """Exact McNemar test: (only a correct, only b correct, p). Assumes independent alarms."""
    b, c = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    return b, c, float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0


class RecordBootstrap:
    """Bootstrap that resamples whole patient records, because alarms of one record are correlated.

    AUROC and Challenge score are evaluated for every method on the *same* resampled
    records, so differences between methods are paired.
    """

    def __init__(self, y, record, replicates=10_000, seed=11):
        self.y = np.asarray(y).astype(int)
        codes, labels = record_codes(record)
        self.rec, self.n = codes, len(labels)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(self.n, np.ones(self.n) / self.n, size=replicates).astype(np.float32)
        self.pos, self.neg = np.flatnonzero(self.y == 1), np.flatnonzero(self.y == 0)
        self._mp = np.zeros((self.n, len(self.pos)), np.float32)
        self._mp[codes[self.pos], np.arange(len(self.pos))] = 1
        self._mn = np.zeros((len(self.neg), self.n), np.float32)
        self._mn[np.arange(len(self.neg)), codes[self.neg]] = 1

    def _count(self, condition):
        return self.weights @ np.bincount(self.rec, condition, self.n)

    def auroc(self, p):
        a, b = p[self.pos][:, None], p[self.neg][None]
        wins = self._mp @ ((a > b) + 0.5 * (a == b)).astype(np.float32) @ self._mn
        total = (self.weights @ self._mp.sum(1)) * (self.weights @ self._mn.sum(0))
        return np.einsum("br,br->b", self.weights @ wins, self.weights) / total

    def score(self, d):
        y = self.y == 1
        correct = self._count(d == y)
        return 100 * correct / (correct + self._count(d & ~y) + 5 * self._count(~d & y))


def record_codes(values):
    """Integer code per value, in order of appearance, and the distinct values."""
    seen, codes = {}, np.empty(len(values), int)
    for i, v in enumerate(values):
        codes[i] = seen.setdefault(v, len(seen))
    return codes, list(seen)


def interval(v):
    return tuple(np.quantile(v, [0.025, 0.975]))


def bootstrap_p(diff):
    """Two-sided p value: twice the smaller share of replicates on either side of zero."""
    return min(1.0, 2 * (min((diff <= 0).sum(), (diff >= 0).sum()) + 1) / (len(diff) + 1))
