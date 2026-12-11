"""Live Input Style ('Mirror') tracker and embedding-space style blender.

Faithful Python port of Google's `examples/hello_a2a/HelloA2aLiveStyle.{h,cc}`:
- Records 48 kHz mono input frames into a 10 s sliding ring buffer.
- Once 8 s (`kMinFrames = 200`) of audio are recorded, and every 1 s
  (`kHopFrames = 25`) thereafter, decimates 48 kHz -> 16 kHz with a 3-sample
  anti-aliasing box average, peak-normalizes to 0.95 (capped at 16x), and
  encodes on a dedicated background CPU thread with MusicCoCa (0 ms GPU cost).
- Maintains an L2-normalized exponential moving average of the last 30 live
  embeddings (`kOldestWeight = 0.1`) and blends with the active 12-level
  prompt/preset tokens in 768-d embedding space before requantizing.
"""

from __future__ import annotations

import collections
import logging
import threading
import time

import numpy as np

from magenta_rt import audio, musiccoca
from magenta_rt.config import MUSICCOCA

logger = logging.getLogger(__name__)

SOURCE_RATE = 48_000
ENCODER_RATE = 16_000
DECIM = SOURCE_RATE // ENCODER_RATE  # 3
FRAME_SAMPLES = 1920
WINDOW_SECONDS = 10
WINDOW_SAMPLES = WINDOW_SECONDS * SOURCE_RATE  # 480,000
ENCODER_SAMPLES = WINDOW_SECONDS * ENCODER_RATE  # 160,000
WINDOW_FRAMES = WINDOW_SAMPLES // FRAME_SAMPLES  # 250
MIN_FRAMES = 200  # 8 s before first embedding (left-padded with 2 s silence)
HOP_FRAMES = 25  # 1 s hop
HISTORY_SIZE = 30
OLDEST_WEIGHT = 0.1
DECAY = float(OLDEST_WEIGHT ** (1.0 / (HISTORY_SIZE - 1)))
MIN_RMS = 0.005  # ~ -46 dBFS floor
PEAK_TARGET = 0.95
MAX_GAIN = 16.0  # +24 dB cap


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return (vec / norm).astype(np.float32)


class MusicCoCaCodebooks:
    """Fast NumPy RVQ dequantizer/quantizer extracted from MusicCoCa's TFLite quantizer.

    Verified 12/12 exact match against `pretrained_vector_quantizer.tflite`
    (the TFLite graph stores `-2 * codebook` in tensors `mul`, `mul_1`..`mul_11`).
    """

    def __init__(self, style_model: musiccoca.MusicCoCa) -> None:
        self._style_model = style_model
        # Trigger lazy TFLite quantizer load by tokenizing a unit vector.
        dummy = np.zeros((MUSICCOCA.embedding_size,), dtype=np.float32)
        dummy[0] = 1.0
        _ = style_model.tokenize(dummy)
        q = style_model._quantizer
        if q is None:
            raise RuntimeError("MusicCoCa quantizer failed to initialize.")

        name_to_idx = {t["name"]: t["index"] for t in q.get_tensor_details()}
        names = ["mul"] + [f"mul_{i}" for i in range(1, MUSICCOCA.rvq_levels)]
        missing = [n for n in names if n not in name_to_idx]
        if missing:
            raise RuntimeError(f"Unexpected MusicCoCa quantizer layout; missing {missing}")

        # Each tensor has shape (1024, 768) storing -2 * C_k.
        self._codebooks = np.stack(
            [-0.5 * q.get_tensor(name_to_idx[n]).astype(np.float32) for n in names],
            axis=0,
        )  # (12, 1024, 768)
        self._cb_norm_sq = np.sum(self._codebooks * self._codebooks, axis=-1)  # (12, 1024)

    def dequantize(self, tokens: list[int] | np.ndarray) -> np.ndarray:
        """Sum codebook vectors for non-negative tokens -> (768,) float32."""
        out = np.zeros((MUSICCOCA.embedding_size,), dtype=np.float32)
        for k, tok in enumerate(tokens[: MUSICCOCA.rvq_levels]):
            t = int(tok)
            if 0 <= t < MUSICCOCA.codebook_size:
                out += self._codebooks[k, t]
        return out

    def quantize(self, embedding: np.ndarray) -> list[int]:
        """Greedy 12-level RVQ quantization of an embedding (L2-normalized first)."""
        normed = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        if normed is None:
            return [-1] * MUSICCOCA.rvq_levels
        residual = normed.copy()
        codes: list[int] = []
        for k in range(MUSICCOCA.rvq_levels):
            # argmin_j ||r - c_j||^2 = argmin_j (||c_j||^2 - 2 r·c_j)
            scores = self._cb_norm_sq[k] - 2.0 * (self._codebooks[k] @ residual)
            idx = int(np.argmin(scores))
            codes.append(idx)
            residual -= self._codebooks[k, idx]
        return codes


class LiveStyleTracker:
    """Tracks live audio's MusicCoCa style on a background CPU thread and blends with prompts."""

    def __init__(self, style_model: musiccoca.MusicCoCa) -> None:
        self._style_model = style_model
        self._codebooks = MusicCoCaCodebooks(style_model)
        self._encode_lock = threading.Lock()  # Protects TFLite interpreter calls if needed.

        # Ring buffer owned by inference thread.
        self._ring = np.zeros((WINDOW_SAMPLES,), dtype=np.float32)
        self._ring_pos = 0
        self._frames_recorded = 0
        self._frames_until_capture = 0

        # Shared state with worker thread.
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending_window: np.ndarray | None = None
        self._history: collections.deque[np.ndarray] = collections.deque(maxlen=HISTORY_SIZE)
        self._live_embedding: np.ndarray | None = None
        self._version = 0
        self._last_encode_ms = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

        # Cached blend result so inference loop pays ~0 us when nothing changed.
        self._blend_cache_key: tuple[tuple[int, ...], float, int] | None = None
        self._blend_cache_tokens: list[int] | None = None

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop, name="mrt3-live-style", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def reset(self) -> None:
        """Reset recorded audio buffer (and live style history) for a new song."""
        self._ring.fill(0.0)
        self._ring_pos = 0
        self._frames_recorded = 0
        self._frames_until_capture = 0
        with self._lock:
            self._pending_window = None
            self._history.clear()
            self._live_embedding = None
            self._version += 1
            self._blend_cache_key = None
            self._blend_cache_tokens = None

    @property
    def has_embedding(self) -> bool:
        with self._lock:
            return self._live_embedding is not None

    @property
    def progress_sec(self) -> float:
        return min(self._frames_recorded, MIN_FRAMES) / 25.0

    @property
    def min_sec(self) -> float:
        return MIN_FRAMES / 25.0

    def push_frame(self, stereo_or_mono: np.ndarray) -> None:
        """Feed one 1920-sample 48 kHz frame from the inference thread."""
        arr = np.asarray(stereo_or_mono, dtype=np.float32)
        mono = arr.mean(axis=1) if arr.ndim == 2 else arr
        if mono.shape[0] != FRAME_SAMPLES:
            return

        end = self._ring_pos + FRAME_SAMPLES
        if end <= WINDOW_SAMPLES:
            self._ring[self._ring_pos : end] = mono
        else:
            first = WINDOW_SAMPLES - self._ring_pos
            self._ring[self._ring_pos :] = mono[:first]
            self._ring[: FRAME_SAMPLES - first] = mono[first:]
        self._ring_pos = end % WINDOW_SAMPLES

        if self._frames_recorded < WINDOW_FRAMES:
            self._frames_recorded += 1

        if self._frames_recorded < MIN_FRAMES:
            return
        if self._frames_until_capture > 0:
            self._frames_until_capture -= 1
            return
        self._frames_until_capture = HOP_FRAMES - 1

        # Extract the newest `frames_recorded` frames and decimate 48k -> 16k with 3-sample box avg.
        rec_samples = self._frames_recorded * FRAME_SAMPLES
        start = (self._ring_pos - rec_samples) % WINDOW_SAMPLES
        if start + rec_samples <= WINDOW_SAMPLES:
            recent = self._ring[start : start + rec_samples]
        else:
            recent = np.concatenate([self._ring[start:], self._ring[: (start + rec_samples) % WINDOW_SAMPLES]])

        decimated = recent.reshape(-1, DECIM).mean(axis=1).astype(np.float32)
        rms = float(np.sqrt(np.mean(decimated * decimated))) if decimated.size else 0.0
        if rms < MIN_RMS:
            # Skip silent windows (same as HelloA2aLiveStyle.cc:66) so silence doesn't wash out style.
            self._frames_recorded = 0
            self._frames_until_capture = 0
            return

        peak = float(np.max(np.abs(decimated))) if decimated.size else 0.0
        if peak > 0.0:
            gain = min(PEAK_TARGET / peak, MAX_GAIN)
            if gain != 1.0:
                decimated = decimated * gain

        window = np.zeros((ENCODER_SAMPLES,), dtype=np.float32)
        pad = ENCODER_SAMPLES - decimated.shape[0]
        window[pad:] = decimated

        with self._cond:
            self._pending_window = window
            self._cond.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._running and self._pending_window is None:
                    self._cond.wait(timeout=0.5)
                if not self._running:
                    return
                window = self._pending_window
                self._pending_window = None

            if window is None:
                continue

            t0 = time.perf_counter()
            try:
                wav = audio.Waveform(window[:, np.newaxis], ENCODER_RATE)
                with self._encode_lock:
                    emb = self._style_model.embed(wav, pool_across_time=True)
                normed = _l2_normalize(np.asarray(emb, dtype=np.float32))
                if normed is None:
                    continue
                with self._lock:
                    self._history.appendleft(normed)
                    avg = np.zeros((MUSICCOCA.embedding_size,), dtype=np.float32)
                    w = 1.0
                    for h in self._history:
                        avg += w * h
                        w *= DECAY
                    avg_normed = _l2_normalize(avg)
                    if avg_normed is not None:
                        self._live_embedding = avg_normed
                        self._version += 1
                        self._last_encode_ms = (time.perf_counter() - t0) * 1000.0
            except Exception:
                logger.exception("LiveStyleTracker MusicCoCa audio embed failed")

    def blend_tokens(
        self, prompt_tokens_12: list[int], live_weight: float
    ) -> list[int]:
        """Blend 12-level prompt tokens with live input MusicCoCa embedding.

        Fast (<1 ms) and cached by `(prompt_tokens, live_weight, embedding_version)`.
        """
        w_live = max(0.0, min(1.0, float(live_weight)))
        if w_live <= 0.0:
            return list(prompt_tokens_12)

        with self._lock:
            live_emb = self._live_embedding
            ver = self._version
        if live_emb is None:
            return list(prompt_tokens_12)

        key = (tuple(int(t) for t in prompt_tokens_12), round(w_live, 4), ver)
        if self._blend_cache_key == key and self._blend_cache_tokens is not None:
            return list(self._blend_cache_tokens)

        mix = np.zeros((MUSICCOCA.embedding_size,), dtype=np.float32)
        w_prompt = max(0.0, 1.0 - w_live)
        has_prompt = any(int(t) >= 0 for t in prompt_tokens_12)
        if has_prompt and w_prompt > 0.0:
            p_emb = _l2_normalize(self._codebooks.dequantize(prompt_tokens_12))
            if p_emb is not None:
                mix += w_prompt * p_emb
        mix += w_live * live_emb

        normed_mix = _l2_normalize(mix)
        if normed_mix is None:
            tokens = list(prompt_tokens_12)
        else:
            tokens = self._codebooks.quantize(normed_mix)

        self._blend_cache_key = key
        self._blend_cache_tokens = tokens
        return list(tokens)
