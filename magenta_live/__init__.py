"""Live Magenta RealTime 3 (JAX/Linux) accompaniment package."""

from .audio_io import FRAME_RATE, FRAME_SAMPLES, SAMPLE_RATE, load_audio, write_wav
from .encoder import EncoderStreamState, JaxSpectroStreamEncoder
from .engine import A2AStreamState, MagentaRTA2AJax, StepStats

__all__ = [
    "A2AStreamState",
    "EncoderStreamState",
    "FRAME_RATE",
    "FRAME_SAMPLES",
    "JaxSpectroStreamEncoder",
    "MagentaRTA2AJax",
    "SAMPLE_RATE",
    "StepStats",
    "load_audio",
    "write_wav",
]
