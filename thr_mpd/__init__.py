"""THR-MPD with the RG-DTA dynamic attention mechanism."""

from .data import ExperimentConfig, load_config
from .engine import run_experiment

__all__ = ["ExperimentConfig", "load_config", "run_experiment"]
