"""PRB-Net and the compared networks."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import METHODS


class SEResidualBlock(nn.Module):
    """Two convolutions (kernel 7) with squeeze-and-excitation and a residual connection."""

    def __init__(self, c_in, c_out, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 7, stride, 3 * dilation, dilation, bias=False)
        self.conv2 = nn.Conv1d(c_out, c_out, 7, 1, 3 * dilation, dilation, bias=False)
        self.norm1, self.norm2 = nn.BatchNorm1d(c_out), nn.BatchNorm1d(c_out)
        self.excite = nn.Sequential(nn.Linear(c_out, c_out // 8), nn.ReLU(), nn.Linear(c_out // 8, c_out), nn.Sigmoid())
        self.skip = nn.Identity() if c_in == c_out and stride == 1 else nn.Sequential(
            nn.AvgPool1d(stride, stride) if stride > 1 else nn.Identity(),
            nn.Conv1d(c_in, c_out, 1, bias=False), nn.BatchNorm1d(c_out))
        self.dropout = nn.Dropout(0.15)

    def forward(self, x):
        r = self.norm2(self.conv2(self.dropout(F.relu(self.norm1(self.conv1(x))))))
        return F.relu(r * self.excite(r.mean(-1))[..., None] + self.skip(x))


class Encoder(nn.Module):
    """Shared SE-ResNet: U (12 x 2500) to frame features H (128 x 250, one frame per 40 ms)."""

    def __init__(self, dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(12, 48, 15, 1, 7, bias=False), nn.BatchNorm1d(48), nn.ReLU(),
            SEResidualBlock(48, 64, stride=2), SEResidualBlock(64, 96, stride=5), SEResidualBlock(96, dim),
            SEResidualBlock(dim, dim, dilation=2), SEResidualBlock(dim, dim, dilation=2))

    def forward(self, x):
        return self.net(x)


def _conv(c_in, c_out, kernel, padding):
    return [nn.Conv1d(c_in, c_out, kernel, padding=padding), nn.BatchNorm1d(c_out), nn.ReLU()]


class LocalHead(nn.Module):
    """Local response q_k from 280 ms of ECG, its similarity to the patient's beat and the masks.

    Pulse channels are withheld because QRS morphology is an electrical property.
    """

    CHANNELS = [0, 1, 4, 5, 6, 7, 10, 11]

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(*_conv(8, 32, 15, 7), *_conv(32, 32, 15, 7), nn.MaxPool1d(2),
                                 *_conv(32, 48, 9, 4), *_conv(48, 48, 9, 4), nn.AvgPool1d(5), nn.Conv1d(48, 1, 1))
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, u):
        return self.net(u[:, self.CHANNELS])[:, 0]


class NoisyOr(nn.Module):
    """Accumulates gated evidence v_k into the log-odds that at least one frame carries it.

    P_any = 1 - prod_k (1 - v_k); the result is scaled by softplus(alpha) and shifted by gamma.
    """

    def __init__(self):
        super().__init__()
        self.alpha, self.gamma = nn.Parameter(torch.tensor(-1.0)), nn.Parameter(torch.tensor(0.0))

    def forward(self, v):
        log_none = torch.log1p(-v.float().clamp(max=1 - 1e-6)).sum(1)
        log_odds = torch.log(-torch.expm1(log_none) + 1e-7) - log_none
        return F.softplus(self.alpha) * log_odds.clamp(-60, 60) + self.gamma


class PooledHead(nn.Module):
    """Pooling over time followed by a linear layer: the pooled alarm logit."""

    def __init__(self, kind, dim):
        super().__init__()
        self.kind, self.dropout, self.out = kind, nn.Dropout(0.3), nn.Linear(dim, 1)
        if kind == "attention":
            self.v, self.u, self.w = nn.Linear(dim, 48), nn.Linear(dim, 48), nn.Linear(48, 1)
        elif kind == "recurrent":
            self.gru = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)

    def forward(self, h):
        if self.kind == "average":
            z = h.mean(-1)
        elif self.kind == "max":
            z = h.amax(-1)
        elif self.kind == "recurrent":
            z = self.gru(h.transpose(1, 2))[0].mean(1)
        else:
            t = h.transpose(1, 2)
            z = (torch.softmax(self.w(torch.tanh(self.v(t)) * torch.sigmoid(self.u(t))), 1) * t).sum(1)
        return self.out(self.dropout(z))[:, 0]


class FCN(nn.Module):
    """Fully convolutional network, the architecture family of the VTaC benchmark baseline."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(*_conv(12, 128, 8, "same"), *_conv(128, 256, 5, "same"), *_conv(256, 128, 3, "same"))
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.out(self.net(x).mean(-1))[:, 0]


class AlarmNet(nn.Module):
    """PRB-Net with its default configuration; the other configurations are the compared networks.

    Returns a dictionary with
      ``logit``        alarm logit z,
      ``beat_logit``   logit of the beat probability p_k per frame,
      ``beat``         p_k, ``local`` q_k and ``evidence`` v_k = p_k q_k (when the pathway is present).
    """

    def __init__(self, config, dim=128):
        super().__init__()
        self.config = config
        if config.arch == "fcn":
            self.fcn = FCN()
            return
        self.encoder = Encoder(dim)
        self.timing_head = nn.Conv1d(dim, 1, 1)
        nn.init.constant_(self.timing_head.bias, -2.0)
        self.pooled_head = (nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * dim, 1)) if config.siamese
                            else PooledHead(config.pooling, dim))
        if config.beat_evidence:
            self.local_head = LocalHead() if config.local_head else nn.Conv1d(dim, 1, 1)
            self.noisy_or = NoisyOr()

    def forward(self, u, u_earlier=None):
        if self.config.arch == "fcn":
            return {"logit": self.fcn(u)}
        h = self.encoder(u)
        out = {"beat_logit": self.timing_head(h)[:, 0]}
        if self.config.siamese:
            now, before = h.mean(-1), self.encoder(u_earlier).mean(-1)
            z = self.pooled_head(torch.cat([now, now - before], 1))[:, 0]
        else:
            z = self.pooled_head(h)
        if self.config.beat_evidence:
            p = torch.sigmoid(out["beat_logit"].float())
            q = torch.sigmoid((self.local_head(u) if self.config.local_head else self.local_head(h)[:, 0]).float())
            v = p * q
            z = z + self.noisy_or(v)
            out.update(beat=p, local=q, evidence=v)
        out["logit"] = z
        return out


def build_model(method="prb_net"):
    """Network for one key of :data:`prbnet.config.METHODS`."""
    return AlarmNet(METHODS[method])


def load_notebook_checkpoint(model, state):
    """Load weights saved by ``notebooks/prb_net_vtac_kaggle.ipynb``, whose layers have shorter names but the same order."""
    own = model.state_dict()
    assert [tuple(v.shape) for v in own.values()] == [tuple(v.shape) for v in state.values()], "different architecture"
    model.load_state_dict(dict(zip(own, state.values())))
    return model
