"""Performance, record-level statistics and threshold stability from saved predictions.

    python scripts/analyze.py                                  # published predictions
    python scripts/analyze.py --predictions runs --out runs    # your own run

No GPU and no signals are needed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prbnet import metrics as M  # noqa: E402
from prbnet.config import METHOD_NAMES  # noqa: E402

REFERENCE = "prb_net"
INTERVALS = {"development": (1000, 0), "test": (2000, 1)}   # replicates and seed of the single-method intervals
TARGETS = (0.90, 0.95, 0.97, 0.99)


def load(folder):
    dev = pd.read_csv(Path(folder) / "development_predictions.csv")
    test = pd.read_csv(Path(folder) / "test_predictions.csv")
    return dev, test, [k for k in METHOD_NAMES if k in dev]


def performance(table, keys, decisions, replicates, seed):
    """Metrics of every method with 95% intervals from resampled patient records."""
    y, rows = table.y.values, []
    groups = [np.flatnonzero(table.record.values == g) for g in np.unique(table.record)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(replicates)]
    for k in keys:
        p, d = table[k].values, decisions[k]
        a = M.interval([M.auroc(y[i], p[i]) for i in draws])
        s = M.interval([M.challenge_score(y[i], d[i]) for i in draws])
        m = M.summary(y, p, d)
        rows.append(dict(method=METHOD_NAMES[k], auroc=m.pop("auroc"), auroc_low=a[0], auroc_high=a[1], auprc=m.pop("auprc"),
                         challenge_score=m.pop("challenge_score"), score_low=s[0], score_high=s[1], **m))
    return pd.DataFrame(rows)


def comparisons(table, keys, decisions, boot):
    """PRB-Net minus every alternative, on the same resampled records."""
    y, rows = table.y.values, []
    a0, s0 = boot.auroc(table[REFERENCE].values), boot.score(decisions[REFERENCE])
    for k in keys:
        if k == REFERENCE:
            continue
        da, ds = a0 - boot.auroc(table[k].values), s0 - boot.score(decisions[k])
        _, p_delong = M.delong_test(y, table[REFERENCE].values, table[k].values)
        only_ref, only_other, p_mcnemar = M.mcnemar_test(decisions[REFERENCE] == (y == 1), decisions[k] == (y == 1))
        rows.append(dict(compared_with=METHOD_NAMES[k],
                         auroc_difference=M.auroc(y, table[REFERENCE]) - M.auroc(y, table[k]),
                         auroc_low=M.interval(da)[0], auroc_high=M.interval(da)[1], auroc_p=M.bootstrap_p(da),
                         score_difference=M.challenge_score(y, decisions[REFERENCE]) - M.challenge_score(y, decisions[k]),
                         score_low=M.interval(ds)[0], score_high=M.interval(ds)[1], score_p=M.bootstrap_p(ds),
                         delong_p=p_delong, only_prb_net_correct=only_ref, only_other_correct=only_other, mcnemar_p=p_mcnemar))
    t = pd.DataFrame(rows)
    for c in ("auroc_p", "score_p", "delong_p", "mcnemar_p"):
        t.insert(t.columns.get_loc(c) + 1, c + "_holm", M.holm(t[c]))
    return t


def operating_points(dev, test, keys):
    rows = []
    for k in keys:
        for target in TARGETS:
            t = np.quantile(dev[k][dev.y == 1], 1 - target)
            tp, tn, fp, fn = M.confusion(test.y.values, test[k].values >= t)
            rows.append(dict(method=METHOD_NAMES[k], target_sensitivity=target, development_specificity=(dev[k][dev.y == 0] < t).mean(),
                             test_sensitivity=tp / (tp + fn), test_specificity=tn / (tn + fp)))
    return pd.DataFrame(rows)


def threshold_stability(dev, test, keys, replicates=1000, seed=7):
    """Select every threshold again on resampled development records and rescore the test set.

    "joint" also resamples the test records.
    """
    rng = np.random.default_rng(seed)
    groups = lambda r: [np.flatnonzero(M.record_codes(r)[0] == i) for i in range(r.nunique())]
    g_dev, g_test = groups(dev.record), groups(test.record)
    y_dev, y_test = dev.y.values, test.y.values
    p_dev, p_test = dev[keys].values.T, test[keys].values.T
    fixed, joint, thresholds = (np.zeros((replicates, len(keys))) for _ in range(3))
    for b in range(replicates):
        i = np.concatenate([g_dev[j] for j in rng.integers(0, len(g_dev), len(g_dev))])
        j = np.concatenate([g_test[j] for j in rng.integers(0, len(g_test), len(g_test))])
        for m in range(len(keys)):
            t = thresholds[b, m] = M.select_threshold(y_dev[i], p_dev[m][i])
            fixed[b, m] = M.challenge_score(y_test, p_test[m] >= t)
            joint[b, m] = M.challenge_score(y_test[j], p_test[m][j] >= t)
    r, rows = keys.index(REFERENCE), []
    for m, k in enumerate(keys):
        t0, d = M.select_threshold(y_dev, p_dev[m]), joint[:, r] - joint[:, m]
        rows.append(dict(method=METHOD_NAMES[k], threshold=t0, threshold_low=M.interval(thresholds[:, m])[0],
                         threshold_high=M.interval(thresholds[:, m])[1], selected_score=M.challenge_score(y_test, p_test[m] >= t0),
                         median_score=np.median(fixed[:, m]), score_low=M.interval(fixed[:, m])[0], score_high=M.interval(fixed[:, m])[1],
                         ranked_first=(fixed.argmax(1) == m).mean(), joint_difference=np.median(d),
                         joint_low=M.interval(d)[0], joint_high=M.interval(d)[1], prb_net_higher=(d > 0).mean()))
    table = pd.DataFrame(rows)
    table.loc[r, ["joint_difference", "joint_low", "joint_high", "prb_net_higher"]] = np.nan
    return table, fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=ROOT / "results" / "predictions")
    ap.add_argument("--out", default=ROOT / "results")
    ap.add_argument("--replicates", type=int, default=10_000)
    args = ap.parse_args()
    dev, test, keys = load(args.predictions)
    out = Path(args.out) / "tables"
    out.mkdir(parents=True, exist_ok=True)

    d_dev = {k: M.cross_fitted_decisions(dev.y.values, dev[k].values, dev.fold.values) for k in keys}
    d_test = {k: test[k].values >= M.select_threshold(dev.y.values, dev[k].values) for k in keys}
    tables = {}
    for name, table, d in (("development", dev, d_dev), ("test", test, d_test)):
        tables[f"performance_{name}"] = performance(table, keys, d, *INTERVALS[name])
        if REFERENCE in keys and len(keys) > 1:
            boot = M.RecordBootstrap(table.y, table.record, args.replicates)
            tables[f"comparison_{name}"] = comparisons(table, keys, d, boot)
    tables["operating_points"] = operating_points(dev, test, keys)
    if REFERENCE in keys:
        tables["threshold_stability"], _ = threshold_stability(dev, test, keys)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    show = ["method", "auroc", "auroc_low", "auroc_high", "challenge_score", "score_low", "score_high", "sensitivity", "specificity"]
    print("Official test set\n" + tables["performance_test"][show].round(4).to_string(index=False))
    print(f"\n{len(tables)} tables written to {out}")


if __name__ == "__main__":
    main()
