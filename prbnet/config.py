"""Signal constants, training settings and the twelve compared methods."""

from dataclasses import dataclass

FS = 250            # sampling rate (Hz)
ONSET = 75_000      # sample index of the alarm in every VTaC recording
SEGMENT = 40 * FS   # signal kept before the alarm: 29.5 s reference + 0.5 s margin + 10 s window
WINDOW = 2_500      # alarm window: 10 s
MARGIN = 125        # room for the random shift used in training: 0.5 s
STRIDE = 10         # samples per output frame: 40 ms
FRAMES = WINDOW // STRIDE


@dataclass(frozen=True)
class TrainConfig:
    folds: int = 5
    seeds: tuple = (0, 1, 2)
    epochs: int = 30
    batch_size: int = 96
    max_lr: float = 2e-3
    weight_decay: float = 1e-2
    beat_loss_weight: float = 0.5   # lambda in the total loss
    beat_pos_weight: float = 4.0    # omega in the beat-timing loss
    label_smoothing: tuple = (0.96, 0.02)
    grad_clip: float = 2.0


@dataclass(frozen=True)
class MethodConfig:
    """One compared network. The defaults describe PRB-Net."""

    name: str
    group: str
    arch: str = "se_resnet"         # "se_resnet" or "fcn"
    reference: bool = True          # similarity to the patient's own median beat
    beat_timing: bool = True        # beat-timing supervision of the encoder
    beat_evidence: bool = True      # gated beat-evidence pathway
    local_head: bool = True         # 280 ms local head (False: read the encoder features)
    pooling: str = "average"        # "average", "attention", "max" or "recurrent"
    siamese: bool = False           # contrast with an earlier segment


METHODS = {
    "prb_net": MethodConfig("PRB-Net", "Proposed"),
    "no_reference": MethodConfig("w/o patient reference", "Ablation", reference=False),
    "no_timing": MethodConfig("w/o beat timing", "Ablation", beat_timing=False),
    "wide_context": MethodConfig("Wide-context head", "Ablation", local_head=False),
    "average_pooling": MethodConfig("Average pooling", "Ablation", beat_evidence=False),
    "plain_encoder": MethodConfig("Plain encoder", "Ablation", reference=False, beat_timing=False, beat_evidence=False),
    "attention_pooling": MethodConfig("Attention pooling", "Pooling", beat_evidence=False, pooling="attention"),
    "max_pooling": MethodConfig("Max pooling", "Pooling", beat_evidence=False, pooling="max"),
    "recurrent_pooling": MethodConfig("Recurrent pooling", "Pooling", beat_evidence=False, pooling="recurrent"),
    "siamese": MethodConfig("Siamese-style reference", "Established", reference=False, beat_timing=False,
                            beat_evidence=False, siamese=True),
    "fcn": MethodConfig("FCN", "Established", arch="fcn", reference=False, beat_timing=False, beat_evidence=False),
}
GRADIENT_BOOSTING = "gradient_boosting"
METHOD_NAMES = {**{k: m.name for k, m in METHODS.items()}, GRADIENT_BOOSTING: "Gradient boosting"}
METHOD_GROUPS = {**{k: m.group for k, m in METHODS.items()}, GRADIENT_BOOSTING: "Established"}
