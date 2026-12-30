"""PRB-Net: patient-referenced, beat-supervised verification of ventricular tachycardia alarms."""

from .config import METHODS, MethodConfig, TrainConfig
from .models import AlarmNet, build_model

__all__ = ["METHODS", "MethodConfig", "TrainConfig", "AlarmNet", "build_model"]
__version__ = "1.0.0"
