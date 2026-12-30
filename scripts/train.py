"""Five-fold cross-validation on the development alarms, then one evaluation on the official test set.

    python scripts/train.py --data /path/to/vtac                      # PRB-Net
    python scripts/train.py --data /path/to/vtac --methods all        # every compared method

Finished runs are kept in the output folder, so an interrupted experiment resumes.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prbnet.config import GRADIENT_BOOSTING, METHOD_NAMES, METHODS, TrainConfig  # noqa: E402
from prbnet.data import AlarmTensors, VTaC  # noqa: E402
from prbnet.engine import predict, train_one  # noqa: E402
from prbnet.metrics import auroc  # noqa: E402
from prbnet.models import build_model  # noqa: E402

sigmoid = lambda z: 1 / (1 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="VTaC folder or zip file")
    ap.add_argument("--out", default="runs", help="output folder")
    ap.add_argument("--methods", nargs="+", default=["prb_net"], choices=[*METHOD_NAMES, "all"])
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(TrainConfig.seeds))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    methods = list(METHOD_NAMES) if "all" in args.methods else args.methods
    cfg = replace(TrainConfig(), epochs=args.epochs, seeds=tuple(args.seeds))
    out = Path(args.out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    vtac = VTaC(args.data)
    dev, test = vtac.splits()
    print(f"{len(dev)} development and {len(test)} official test alarms")
    dev_x, test_x = (AlarmTensors(vtac, t.event, args.device) for t in (dev, test))
    y, record = dev.y.values.astype(np.float32), dev.record.values
    fold_of = np.zeros(len(dev), int)
    splitter = StratifiedGroupKFold(cfg.folds, shuffle=True, random_state=0)
    for f, (_, held) in enumerate(splitter.split(y, y, record)):
        fold_of[held] = f

    dev_out, test_out = dev.assign(fold=fold_of), test.copy()
    for method in methods:
        oof, held_out = np.zeros((len(cfg.seeds), len(dev))), []
        for s, seed in enumerate(cfg.seeds):
            for f in range(cfg.folds):
                here = fold_of == f
                if method == GRADIENT_BOOSTING:
                    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                           l2_regularization=1.0, random_state=seed)
                    model.fit(dev_x.descriptors.values[~here], y[~here])
                    oof[s, here] = model.predict_proba(dev_x.descriptors.values[here])[:, 1]
                    held_out.append(model.predict_proba(test_x.descriptors.values)[:, 1])
                    continue
                path = out / "checkpoints" / f"{method}_fold{f}_seed{seed}.pt"
                if path.exists():
                    model = build_model(method).to(args.device)
                    model.load_state_dict(torch.load(path, map_location=args.device))
                else:
                    model, _ = train_one(method, dev_x, y, record, fold_of, f, seed, cfg)
                    torch.save(model.state_dict(), path)
                oof[s, here] = sigmoid(predict(model, dev_x, np.flatnonzero(here)))
                held_out.append(sigmoid(predict(model, test_x)))
                print(f"{METHOD_NAMES[method]}: fold {f + 1}, seed {seed}, AUROC {auroc(y[here], oof[s, here]):.4f}", flush=True)
        dev_out[method], test_out[method] = oof.mean(0), np.mean(held_out, 0)
        dev_out.to_csv(out / "development_predictions.csv", index=False)
        test_out.to_csv(out / "test_predictions.csv", index=False)
    print(f"Predictions written to {out}. Next: python scripts/analyze.py --predictions {out}")


if __name__ == "__main__":
    main()
