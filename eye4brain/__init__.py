"""Eye4Brain: Hybrid Quantum-Classical Multimodal EEG-Eye Emotion Recognition."""

from .models import Eye4Brain, UnimodalEye4Brain, build_model, count_parameters

__all__ = ["Eye4Brain", "UnimodalEye4Brain", "build_model", "count_parameters"]
__version__ = "1.0.0"
