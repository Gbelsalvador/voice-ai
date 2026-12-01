"""Reference speech architectures implemented with native PyTorch modules.

Add this directory to ``PYTHONPATH`` (or import its modules by file path) to
use the models independently from the project's baseline training scripts.
"""

from .stt import ConformerCTC, DeepSpeech2, Wav2Letter
from .tts import FastSpeech2, Tacotron2, TransformerTTS
from .advanced_tts import (
    FastSpeech2HiFiGAN,
    HiFiGANGenerator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    VITSCore,
)

__all__ = ["ConformerCTC", "DeepSpeech2", "Wav2Letter", "FastSpeech2", "Tacotron2", "TransformerTTS",
           "HiFiGANGenerator", "MultiPeriodDiscriminator", "MultiScaleDiscriminator", "FastSpeech2HiFiGAN", "VITSCore"]
