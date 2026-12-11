"""Audio loading, saving, and mixing helpers (48 kHz stereo, 1920-sample frames)."""

from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
import scipy.fft
from scipy.io import wavfile

logger = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
FRAME_RATE = 25
FRAME_SAMPLES = 1920  # 40 ms at 48 kHz


def load_audio(wav_path: str | Path) -> np.ndarray:
    """Load a WAV file as float32 [-1, 1] 48 kHz stereo, truncated to whole frames.

    Matches `magenta_rt.mlx.spectrostream.encode.load_audio` without importing MLX.
    """
    sample_rate, audio_samples = wavfile.read(str(wav_path))

    if audio_samples.dtype == np.uint8:
        audio_samples = (audio_samples.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(audio_samples.dtype, np.signedinteger):
        scale = float(-np.iinfo(audio_samples.dtype).min)
        audio_samples = audio_samples.astype(np.float32) / scale
    elif np.issubdtype(audio_samples.dtype, np.unsignedinteger):
        mid = float(np.iinfo(audio_samples.dtype).max + 1) / 2.0
        audio_samples = (audio_samples.astype(np.float32) - mid) / mid
    else:
        audio_samples = audio_samples.astype(np.float32)
        if not np.all(np.isfinite(audio_samples)):
            raise ValueError(f"WAV file {wav_path} contains NaN or infinite samples")

    if audio_samples.ndim == 1:
        audio_samples = audio_samples[:, np.newaxis]

    if audio_samples.shape[1] == 1:
        audio_samples = np.concatenate([audio_samples, audio_samples], axis=1)
    elif audio_samples.shape[1] > 2:
        audio_samples = audio_samples[:, :2]

    if sample_rate != SAMPLE_RATE:
        logger.info("Resampling %s from %d Hz to %d Hz...", wav_path, sample_rate, SAMPLE_RATE)
        n = audio_samples.shape[0]
        new_n = scipy.fft.next_fast_len(n, real=True)
        padded = np.pad(
            audio_samples,
            pad_width=[(0, new_n - n), (0, 0)],
        )
        ys = librosa.resample(
            padded.T,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
            res_type="scipy",
        )
        n_samples = int(np.ceil(n * SAMPLE_RATE / sample_rate))
        ys = librosa.util.fix_length(ys, size=n_samples).T
        if ys.ndim == 1:
            ys = ys[:, np.newaxis]
        audio_samples = ys

    num_frames = audio_samples.shape[0] // FRAME_SAMPLES
    audio_samples = audio_samples[: num_frames * FRAME_SAMPLES]
    return np.ascontiguousarray(audio_samples, dtype=np.float32)


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write float32 [-1, 1] (or int16) stereo/mono samples to a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, -1.0, 1.0)
        pcm = np.round(arr * 32767.0).astype(np.int16)
    elif arr.dtype == np.int16:
        pcm = arr
    else:
        raise ValueError(f"Unsupported sample dtype: {arr.dtype}")
    wavfile.write(str(out_path), sample_rate, pcm)


def rms_dbfs(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(arr * arr)))
    return 20.0 * np.log10(max(rms, 1e-9))


def make_comparison_mix(
    input_samples: np.ndarray,
    output_samples: np.ndarray,
    io_offset_frames: int = 6,
    mode: str = "split",
    input_gain: float = 0.85,
    output_gain: float = 0.85,
) -> np.ndarray:
    """Align input and accompaniment for listening evaluation.

    `mrt3_base` is trained with latency anticipation (content lead ~6-7 frames),
    so delaying `output_samples` by `io_offset_frames` aligns the accompaniment
    against the input track in offline file-to-file comparisons.

    Args:
        input_samples: (N, 2) float32 input audio.
        output_samples: (M, 2) float32 generated accompaniment.
        io_offset_frames: Number of 40 ms frames to delay output relative to input.
        mode: "split" puts input on Left and accompaniment on Right;
              "blend" sums both in stereo.
    """
    delay = max(0, int(io_offset_frames)) * FRAME_SAMPLES
    out_padded = np.concatenate(
        [np.zeros((delay, 2), dtype=np.float32), output_samples.astype(np.float32)],
        axis=0,
    )
    n = min(input_samples.shape[0], out_padded.shape[0])
    inp = input_samples[:n].astype(np.float32) * input_gain
    out = out_padded[:n] * output_gain

    if mode == "split":
        left = inp.mean(axis=1)
        right = out.mean(axis=1)
        mixed = np.stack([left, right], axis=1)
    elif mode == "blend":
        mixed = inp + out
    else:
        raise ValueError(f"Unknown mix mode: {mode!r}")

    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)
