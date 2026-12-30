import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from prbnet import metrics as M  # noqa: E402
from prbnet.config import FRAMES, METHODS, WINDOW, TrainConfig  # noqa: E402
from prbnet.data import AlarmTensors, VTaC  # noqa: E402
from prbnet.engine import forward, loss_fn  # noqa: E402
from prbnet.models import NoisyOr, build_model  # noqa: E402
from prbnet.signals import detect_qrs, patient_similarity  # noqa: E402
from synthetic import write_dataset  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("vtac")
    write_dataset(root, records=6)
    return root


@pytest.fixture(scope="module")
def alarms(dataset):
    vtac = VTaC(dataset)
    return AlarmTensors(vtac, vtac.splits()[0].event, verbose=False)


def test_prb_net_has_the_published_size():
    assert sum(p.numel() for p in build_model("prb_net").parameters()) == 920_921


@pytest.mark.parametrize("method", METHODS)
def test_every_method_trains(method, alarms):
    model = build_model(method).train()
    index = torch.arange(len(alarms))
    out, target = forward(model, alarms, index, train=True)
    loss = loss_fn(out, torch.ones(len(alarms)), target, model.config, TrainConfig())
    loss.backward()
    assert torch.isfinite(loss) and out["logit"].shape == (len(alarms),)
    if model.config.beat_evidence:
        assert out["evidence"].shape == (len(alarms), FRAMES)
        assert torch.equal(out["evidence"], out["beat"] * out["local"])


def test_input_has_twelve_channels(alarms):
    u, target = alarms.batch(torch.arange(3))
    assert u.shape == (3, 12, WINDOW) and target is None


def test_similarity_is_high_for_the_patients_own_beats():
    x = np.zeros(10_000)
    for p in range(100, 9_900, 200):
        x[p - 10:p + 11] += np.hanning(21)
    s, available = patient_similarity(x, 2_500)
    assert available == 1 and s.max() > 0.99 and np.abs(s).max() <= 1.001
    assert detect_qrs(x).sum() == pytest.approx(49, abs=1)


def test_noisy_or_grows_with_evidence():
    layer, weak, strong = NoisyOr(), torch.full((1, FRAMES), 1e-3), torch.full((1, FRAMES), 1e-3)
    strong[0, 100:104] = 0.6
    assert layer(strong) > layer(weak)


def test_published_result_is_reproduced():
    dev = pd.read_csv(ROOT / "results/predictions/development_predictions.csv")
    test = pd.read_csv(ROOT / "results/predictions/test_predictions.csv")
    d = test.prb_net.values >= M.select_threshold(dev.y.values, dev.prb_net.values)
    assert M.confusion(test.y.values, d) == (136, 309, 36, 1)
    assert M.auroc(test.y, test.prb_net) == pytest.approx(0.9803, abs=5e-5)
    assert M.challenge_score(test.y.values, d) == pytest.approx(91.56, abs=5e-3)


def test_training_script_runs_end_to_end(tmp_path):
    write_dataset(tmp_path / "data", records=20)
    cmd = [sys.executable, str(ROOT / "scripts/train.py"), "--data", str(tmp_path / "data"), "--out", str(tmp_path / "runs"),
           "--epochs", "1", "--seeds", "0", "--device", "cpu", "--methods", "prb_net", "gradient_boosting"]
    subprocess.run(cmd, check=True, capture_output=True)
    assert pd.read_csv(tmp_path / "runs/test_predictions.csv").prb_net.between(0, 1).all()
