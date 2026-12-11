"""Real-time PipeWire audio loop for Magenta RealTime 3 (`mrt3_base`) on Linux."""

from __future__ import annotations

import collections
import dataclasses
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE_NAMES

from .audio_io import FRAME_SAMPLES, SAMPLE_RATE, rms_dbfs, write_wav
from .encoder import JaxSpectroStreamEncoder
from .engine import (
    DEFAULT_CFG_SCALES,
    DEFAULT_DAD_ALPHA,
    DEFAULT_STYLE_RESOLUTION,
    MagentaRTA2AJax,
)
from .live_style import LiveStyleTracker

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class AudioDeviceInfo:
    """Serializable audio device descriptor."""

    id: str  # "pipewire" or "jack:<name>"
    index: int | None
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default: bool = False


def list_audio_devices() -> dict[str, list[AudioDeviceInfo]]:
    """Return PipeWire-safe input and output audio devices."""
    hostapis = sd.query_hostapis()
    devs = sd.query_devices()

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []

    pw_idx = next(
        (
            i
            for i, d in enumerate(devs)
            if d["name"] == "pipewire" and hostapis[d["hostapi"]]["name"] == "ALSA"
        ),
        None,
    )
    if pw_idx is None:
        pw_idx = next(
            (
                i
                for i, d in enumerate(devs)
                if d["name"] == "default" and hostapis[d["hostapi"]]["name"] == "ALSA"
            ),
            None,
        )
    if pw_idx is not None:
        d = devs[pw_idx]
        inputs.append(
            AudioDeviceInfo(
                id="pipewire",
                index=pw_idx,
                name="PipeWire System Default",
                hostapi="ALSA/PipeWire",
                max_input_channels=min(2, int(d["max_input_channels"])),
                max_output_channels=0,
                default_samplerate=float(d["default_samplerate"]),
                is_default=True,
            )
        )
        outputs.append(
            AudioDeviceInfo(
                id="pipewire",
                index=pw_idx,
                name="PipeWire System Default",
                hostapi="ALSA/PipeWire",
                max_input_channels=0,
                max_output_channels=min(2, int(d["max_output_channels"])),
                default_samplerate=float(d["default_samplerate"]),
                is_default=True,
            )
        )

    jack_api = next((i for i, h in enumerate(hostapis) if "JACK" in h["name"]), None)
    if jack_api is not None:
        for i, d in enumerate(devs):
            if d["hostapi"] != jack_api:
                continue
            name = str(d["name"])
            max_in = int(d["max_input_channels"])
            max_out = int(d["max_output_channels"])
            if max_in > 0:
                inputs.append(
                    AudioDeviceInfo(
                        id=f"jack:{name}",
                        index=i,
                        name=name,
                        hostapi="PipeWire/JACK",
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=float(d["default_samplerate"]),
                    )
                )
            if max_out > 0:
                outputs.append(
                    AudioDeviceInfo(
                        id=f"jack:{name}",
                        index=i,
                        name=name,
                        hostapi="PipeWire/JACK",
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=float(d["default_samplerate"]),
                    )
                )

    if not inputs or not outputs:
        for i, d in enumerate(devs):
            api_name = str(hostapis[d["hostapi"]]["name"])
            name = str(d["name"])
            max_in = int(d["max_input_channels"])
            max_out = int(d["max_output_channels"])
            if not inputs and max_in > 0:
                inputs.append(
                    AudioDeviceInfo(
                        id=str(i),
                        index=i,
                        name=name,
                        hostapi=api_name,
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=float(d["default_samplerate"]),
                    )
                )
            if not outputs and max_out > 0:
                outputs.append(
                    AudioDeviceInfo(
                        id=str(i),
                        index=i,
                        name=name,
                        hostapi=api_name,
                        max_input_channels=max_in,
                        max_output_channels=max_out,
                        default_samplerate=float(d["default_samplerate"]),
                    )
                )

    return {"inputs": inputs, "outputs": outputs}


def resolve_device(spec: str | int | None, kind: str) -> tuple[int | str | None, str, int]:
    """Resolve a user device spec (None, 'pipewire', 'jack:<name>', index, or substring)."""
    devs = sd.query_devices()
    hostapis = sd.query_hostapis()
    ch_key = "max_input_channels" if kind == "input" else "max_output_channels"

    if spec is None or str(spec).lower() in ("", "default", "pipewire"):
        pw_idx = next(
            (
                i
                for i, d in enumerate(devs)
                if d["name"] == "pipewire" and hostapis[d["hostapi"]]["name"] == "ALSA"
            ),
            None,
        )
        if pw_idx is not None:
            ch = min(2, int(devs[pw_idx][ch_key]))
            return pw_idx, "PipeWire System Default", max(1, ch)
        default_idx = sd.default.device[0 if kind == "input" else 1]
        d = devs[default_idx]
        return default_idx, str(d["name"]), max(1, min(2, int(d[ch_key])))

    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        idx = int(spec)
        d = devs[idx]
        if int(d[ch_key]) <= 0:
            raise ValueError(f"Device [{idx}] {d['name']!r} has no {kind} channels.")
        return idx, f"{d['name']} ({hostapis[d['hostapi']]['name']})", min(2, int(d[ch_key]))

    spec_str = str(spec)
    prefer_jack = False
    if spec_str.startswith("jack:"):
        spec_str = spec_str[5:]
        prefer_jack = True

    needle = spec_str.lower()
    jack_api = next((i for i, h in enumerate(hostapis) if "JACK" in h["name"]), None)
    candidates: list[int] = []
    if jack_api is not None:
        for i, d in enumerate(devs):
            if d["hostapi"] == jack_api and int(d[ch_key]) > 0 and needle in d["name"].lower():
                candidates.append(i)
    if not candidates and not prefer_jack:
        for i, d in enumerate(devs):
            if int(d[ch_key]) > 0 and needle in d["name"].lower():
                candidates.append(i)

    if not candidates:
        raise ValueError(f"No {kind} audio device matching {spec!r}.")
    idx = candidates[0]
    d = devs[idx]
    return idx, f"{d['name']} ({hostapis[d['hostapi']]['name']})", min(2, int(d[ch_key]))


class StereoFifo:
    """Thread-safe FIFO of float32 stereo samples with bounded capacity."""

    def __init__(self, max_samples: int) -> None:
        self._max_samples = int(max_samples)
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._length = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.dropped_samples = 0

    @property
    def available(self) -> int:
        with self._lock:
            return self._length

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._length = 0

    def push(self, samples: np.ndarray) -> int:
        # Always copy: PortAudio reuses the C callback buffer (`indata`) immediately after
        # the callback returns; `np.ascontiguousarray` on stereo float32 returns a zero-copy
        # view that gets overwritten mid-flight, causing 40ms/512-sample boundary crackles!
        arr = np.array(samples, dtype=np.float32, copy=True, order="C")
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        elif arr.shape[1] == 1:
            arr = np.concatenate([arr, arr], axis=1)
        dropped = 0
        with self._cond:
            self._chunks.append(arr)
            self._length += arr.shape[0]
            while self._length > self._max_samples and self._chunks:
                excess = self._length - self._max_samples
                head = self._chunks[0]
                if head.shape[0] <= excess:
                    self._chunks.popleft()
                    self._length -= head.shape[0]
                    dropped += head.shape[0]
                else:
                    self._chunks[0] = head[excess:]
                    self._length -= excess
                    dropped += excess
            if dropped:
                self.dropped_samples += dropped
            self._cond.notify_all()
        return dropped

    def pop_exact(self, n: int, timeout: float = 0.2) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._length < n:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            return self._pop_locked(n)

    def pop_nowait(self, n: int) -> tuple[np.ndarray, int]:
        with self._lock:
            if self._length >= n:
                return self._pop_locked(n), 0
            avail = self._length
            out = np.zeros((n, 2), dtype=np.float32)
            if avail > 0:
                out[:avail] = self._pop_locked(avail)
            return out, n - avail

    def _pop_locked(self, n: int) -> np.ndarray:
        out = np.empty((n, 2), dtype=np.float32)
        written = 0
        while written < n:
            head = self._chunks[0]
            need = n - written
            if head.shape[0] <= need:
                out[written : written + head.shape[0]] = head
                written += head.shape[0]
                self._chunks.popleft()
            else:
                out[written : written + need] = head[:need]
                self._chunks[0] = head[need:]
                written += need
        self._length -= n
        return out


class StereoDelayLine:
    """Zero-allocation circular stereo delay buffer for live `io_offset_frames` control."""

    def __init__(self, max_frames: int = 16) -> None:
        self._size = int(max_frames) * FRAME_SAMPLES
        self._buf = np.zeros((self._size, 2), dtype=np.float32)
        self._write_pos = 0

    def reset(self) -> None:
        self._buf.fill(0.0)
        self._write_pos = 0

    def process(self, block: np.ndarray, delay_frames: float) -> np.ndarray:
        """Write `block` (1920, 2) and read back delayed by `delay_frames` (0..6)."""
        n = block.shape[0]
        delay_samples = int(round(max(0.0, min(6.0, float(delay_frames))) * FRAME_SAMPLES))
        wp = self._write_pos
        end = wp + n
        if end <= self._size:
            self._buf[wp:end] = block
        else:
            first = self._size - wp
            self._buf[wp:] = block[:first]
            self._buf[: n - first] = block[first:]

        rp = (wp - delay_samples) % self._size
        r_end = rp + n
        if r_end <= self._size:
            out = self._buf[rp:r_end].copy()
        else:
            first = self._size - rp
            out = np.concatenate([self._buf[rp:], self._buf[: n - first]], axis=0)

        self._write_pos = end % self._size
        return out


VALID_ROLE_PARTS = {"bass", "drums", "other"}
MAX_RECORDING_SAMPLES = SAMPLE_RATE * 600  # 10-minute RAM safety cap

_FLOAT_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (0.5, 1.5),
    "dad_alpha": (0.8, 1.0),
    "cfg_musiccoca": (-1.0, 4.0),
    "cfg_audio": (0.0, 2.0),
    "cfg_role": (-1.0, 4.0),
    "live_input_style": (0.0, 1.0),
    "input_gain_db": (-24.0, 36.0),
    "output_volume": (0.0, 1.5),
    "input_monitor": (0.0, 1.0),
    "io_offset_frames": (0.0, 6.0),
    "listen_threshold_dbfs": (-50.0, -12.0),
    "listen_in_sec": (0.0, 8.0),
}
_INT_RANGES: dict[str, tuple[int, int]] = {
    "top_k": (1, 100),
    "style_resolution": (0, 12),
}
_BOOL_FIELDS = {"listen_first", "drop_out", "paused"}


def validate_params_update(raw: dict[str, Any]) -> dict[str, Any]:
    """Atomically validate and normalize a dict of LiveParams updates.

    Raises ValueError if any field has an invalid type, non-finite number, or out-of-range value.
    """
    if not isinstance(raw, dict):
        raise ValueError("params must be an object")
    allowed = {f.name for f in dataclasses.fields(LiveParams)}
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in allowed:
            raise ValueError(f"Unknown parameter: {k!r}")
        if k in _FLOAT_RANGES:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{k} must be a finite number")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"{k} must be finite")
            lo, hi = _FLOAT_RANGES[k]
            if fv < lo or fv > hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            clean[k] = fv
        elif k in _INT_RANGES:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{k} must be an integer")
            lo, hi = _INT_RANGES[k]
            if v < lo or v > hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            clean[k] = int(v)
        elif k in _BOOL_FIELDS:
            if not isinstance(v, bool):
                raise ValueError(f"{k} must be a boolean")
            clean[k] = v
        elif k == "prompt":
            if not isinstance(v, str):
                raise ValueError("prompt must be a string")
            if len(v) > 500:
                raise ValueError("prompt must be at most 500 characters")
            clean[k] = v.strip()
        elif k == "preset_id":
            if v is not None and not isinstance(v, str):
                raise ValueError("preset_id must be a string or null")
            if isinstance(v, str) and len(v) > 128:
                raise ValueError("preset_id too long")
            clean[k] = v
        elif k == "role":
            if v in (None, "", "none"):
                clean[k] = None
            elif isinstance(v, str):
                parts = [p.strip().lower() for p in v.split("+") if p.strip()]
                if not parts or any(p not in VALID_ROLE_PARTS for p in parts):
                    raise ValueError(f"Invalid role: {v!r}")
                ordered = sorted(set(parts), key=lambda p: ("bass", "drums", "other").index(p))
                clean[k] = "+".join(ordered)
            else:
                raise ValueError("role must be a string or null")
    return clean


@dataclasses.dataclass
class LiveParams:
    """Live-adjustable accompaniment parameters — defaults match Mac `hello_a2a`."""

    prompt: str = "70s Funk"
    preset_id: str | None = "bass_drums_023"
    role: str | None = "bass+drums+other"  # Mac target_role_{6} = All
    temperature: float = 1.0  # Mac temperature_{1.0f}
    top_k: int = 30  # Mac top_k_{30}
    dad_alpha: float = DEFAULT_DAD_ALPHA  # Mac dad_alpha_{1.0f} (Coherence)
    cfg_musiccoca: float = DEFAULT_CFG_SCALES["musiccoca"]  # Mac 1.4
    cfg_audio: float = DEFAULT_CFG_SCALES["audio"]  # Mac 0.6
    cfg_role: float = DEFAULT_CFG_SCALES["role"]  # Mac 3.6
    style_resolution: int = DEFAULT_STYLE_RESOLUTION  # Mac style_resolution_{4}
    live_input_style: float = 0.1  # Mac live_input_style_{0.1f} (Mirror Input 10%)
    input_gain_db: float = 0.0  # Mac input_gain_db_{0.0f}
    output_volume: float = 1.0  # Mac volume_{1.0f}
    input_monitor: float = 0.0  # Optional dry input pass-through into headphones [0..1]
    io_offset_frames: float = 1.5  # Mac io_offset_frames_{1.5f} (real-time delay line)
    # Listen-first / band-cue controls (matches Mac force_silence_ + SilenceCountdownSec):
    listen_first: bool = True
    listen_threshold_dbfs: float = -34.0
    listen_in_sec: float = 3.0
    drop_out: bool = False
    paused: bool = False


@dataclasses.dataclass
class LiveMetrics:
    """Periodic telemetry snapshot for CLI meter or WebSocket UI."""

    running: bool
    listen_state: str  # "idle" | "waiting" | "counting_in" | "playing" | "dropped_out" | "paused"
    countdown_sec: float
    mirror_ready: bool
    mirror_progress_sec: float
    frames_generated: int
    steps_per_sec: float
    encode_ms_mean: float
    model_ms_mean: float
    step_ms_mean: float
    step_ms_p95: float
    step_ms_max: float
    input_dbfs: float
    input_peak: float
    input_peak_dbfs: float
    output_dbfs: float
    output_peak: float
    output_peak_dbfs: float
    est_latency_ms: float
    in_queue_ms: float
    out_queue_ms: float
    output_underruns: int
    input_overruns: int
    portaudio_xruns: int
    recording: bool
    recorded_sec: float


def _peak_dbfs(peak: float) -> float:
    return float(20.0 * np.log10(max(float(peak), 1e-9)))


class LiveJamSession:
    """Manages live PipeWire audio I/O + JAX streaming encoder + MRT3 + LiveStyleTracker."""

    def __init__(
        self,
        encoder: JaxSpectroStreamEncoder | None = None,
        engine: MagentaRTA2AJax | None = None,
        params: LiveParams | None = None,
        initial_preset_tokens: list[int] | None = None,
        input_device: str | int | None = None,
        output_device: str | int | None = None,
        on_metrics: Callable[[LiveMetrics], None] | None = None,
        metrics_interval_sec: float = 0.5,
        enable_live_style: bool = True,
    ) -> None:
        self.encoder = encoder or JaxSpectroStreamEncoder(
            num_rvq=INPUT_SPECTROSTREAM.rvq_truncation_level,
            compile_step=True,
            fp32_highest_precision=True,
        )
        self.engine = engine or MagentaRTA2AJax(size="mrt3_base")
        self._params_lock = threading.Lock()
        self._params = dataclasses.replace(params) if params is not None else LiveParams()

        # Store full unmasked 12-level prompt tokens so `style_resolution` and
        # `live_input_style` (Mirror) can change live on every frame with zero re-embedding.
        if initial_preset_tokens is not None:
            self._base_style_tokens = self._normalize_tokens_12(initial_preset_tokens)
        else:
            self._base_style_tokens = self._compute_style_tokens_12(self._params.prompt)
        self._role_token: int = self.engine.role_to_token(self._params.role)

        self._live_style: LiveStyleTracker | None = None
        if enable_live_style and getattr(self.engine, "style_model", None) is not None:
            try:
                self._live_style = LiveStyleTracker(self.engine.style_model)
            except Exception:
                logger.exception("LiveStyleTracker init failed; Mirror disabled")

        self.input_device_spec = input_device
        self.output_device_spec = output_device
        self.input_device_name = ""
        self.output_device_name = ""
        self.on_metrics = on_metrics
        self.metrics_interval_sec = float(metrics_interval_sec)

        self._in_fifo = StereoFifo(max_samples=FRAME_SAMPLES * 4)
        self._out_fifo = StereoFifo(max_samples=int(round(FRAME_SAMPLES * 3.5)))
        self._dry_fifo = StereoFifo(max_samples=FRAME_SAMPLES * 4)
        self._delay_line = StereoDelayLine(max_frames=16)

        self._stop_event = threading.Event()
        self._reset_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._duplex_stream: sd.Stream | None = None
        self._hw_latency_ms: float = 0.0

        self._stats_lock = threading.Lock()
        self._output_underruns = 0
        self._input_overruns = 0
        self._portaudio_xruns = 0
        self._frames_generated = 0
        self._last_metrics: LiveMetrics | None = None

        self._rec_lock = threading.Lock()
        self._recording = False
        self._rec_input: list[np.ndarray] = []
        self._rec_output: list[np.ndarray] = []
        self._rec_samples = 0

        self._warmed_up = False

    @staticmethod
    def _normalize_tokens_12(tokens: list[int] | np.ndarray | None) -> list[int]:
        num_rvq = MUSICCOCA.rvq_truncation_level
        if tokens is None:
            return [-1] * num_rvq
        return [int(t) for t in (list(tokens) + [-1] * num_rvq)[:num_rvq]]

    def _compute_style_tokens_12(self, prompt: str) -> list[int]:
        text = prompt.strip()
        if not text:
            return [-1] * MUSICCOCA.rvq_truncation_level
        emb = self.engine.embed_style(text, use_mapper=True)
        # Keep all 12 unmasked levels here; resolution masking happens per-frame after Mirror blend.
        return self.engine.style_to_tokens(emb, style_rvq_levels=MUSICCOCA.rvq_truncation_level)

    def warmup(self, frames: int = 10) -> None:
        if self._warmed_up:
            return
        logger.info("Warming up encoder + MRT3 (%d frames)...", frames)
        t0 = time.perf_counter()
        enc_state = self.encoder.init_stream_state()
        mod_state = self.engine.init_stream_state()
        zero = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
        with self._params_lock:
            st = self.engine.mask_style_tokens(
                self._base_style_tokens, self._params.style_resolution
            )
            rt = self._role_token
            alpha = self._params.dad_alpha
        for _ in range(frames):
            toks, enc_state = self.encoder.encode_stream(zero, state=enc_state, flush=False)
            if toks.shape[0] > 0:
                _, mod_state = self.engine.step_tokens(
                    toks[0], st, rt, mod_state, dad_alpha=alpha
                )
        self._warmed_up = True
        logger.info("Warmup complete in %.2fs", time.perf_counter() - t0)

    def set_devices(self, input_device: str | int | None, output_device: str | int | None) -> None:
        self.input_device_spec = input_device
        self.output_device_spec = output_device

    def reset_stream(self) -> None:
        """Clear model, encoder, delay line, and live-style context for a brand-new song."""
        self._reset_event.set()

    def get_params(self) -> LiveParams:
        with self._params_lock:
            return dataclasses.replace(self._params)

    def update_params(self, preset_tokens: list[int] | None = None, **kwargs) -> LiveParams:
        """Thread-safely validate and update LiveParams fields while running."""
        clean = validate_params_update(kwargs)
        new_base_tokens = None
        if preset_tokens is not None:
            new_base_tokens = self._normalize_tokens_12(preset_tokens)
        elif "prompt" in clean:
            new_base_tokens = self._compute_style_tokens_12(clean["prompt"])
            clean.setdefault("preset_id", None)

        new_role_token = None
        if "role" in clean:
            new_role_token = self.engine.role_to_token(clean["role"])

        with self._params_lock:
            for k, v in clean.items():
                setattr(self._params, k, v)
            if new_base_tokens is not None:
                self._base_style_tokens = new_base_tokens
            if new_role_token is not None:
                self._role_token = new_role_token
            return dataclasses.replace(self._params)

    def start_recording(self) -> None:
        with self._rec_lock:
            if self._recording:
                return
            self._rec_input = []
            self._rec_output = []
            self._rec_samples = 0
            self._recording = True

    def stop_recording(
        self,
        output_path: str | Path,
        input_path: str | Path | None = None,
        mix_path: str | Path | None = None,
    ) -> dict[str, str | float]:
        with self._rec_lock:
            self._recording = False
            rec_in = list(self._rec_input)
            rec_out = list(self._rec_output)
            self._rec_input = []
            self._rec_output = []
            self._rec_samples = 0

        out_arr = (
            np.concatenate(rec_out, axis=0)
            if rec_out
            else np.zeros((0, 2), dtype=np.float32)
        )
        in_arr = (
            np.concatenate(rec_in, axis=0)
            if rec_in
            else np.zeros((0, 2), dtype=np.float32)
        )
        write_wav(output_path, out_arr, SAMPLE_RATE)
        result: dict[str, str | float] = {
            "output_path": str(output_path),
            "duration_sec": float(out_arr.shape[0] / SAMPLE_RATE),
        }
        if input_path is not None and in_arr.shape[0] > 0:
            write_wav(input_path, in_arr, SAMPLE_RATE)
            result["input_path"] = str(input_path)
        if mix_path is not None and in_arr.shape[0] > 0 and out_arr.shape[0] > 0:
            # Content-aligned mix: step encoder adds 1 frame delay -> content lead is 6 frames (240 ms).
            delay = 6 * FRAME_SAMPLES
            out_padded = np.concatenate(
                [np.zeros((delay, 2), dtype=np.float32), out_arr], axis=0
            )
            n = min(in_arr.shape[0], out_padded.shape[0])
            mix = 0.8 * in_arr[:n] + 0.8 * out_padded[:n]
            peak = float(np.max(np.abs(mix))) if mix.size else 0.0
            if peak > 0.98:
                mix = mix * (0.98 / peak)
            write_wav(mix_path, mix, SAMPLE_RATE)
            result["mix_path"] = str(mix_path)
        return result

    @property
    def is_running(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def is_recording(self) -> bool:
        with self._rec_lock:
            return self._recording

    @property
    def last_metrics(self) -> LiveMetrics | None:
        with self._stats_lock:
            return self._last_metrics

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        if self._duplex_stream is not None or self._in_stream is not None or self._out_stream is not None:
            self._close_streams()

        self.warmup()

        in_dev, in_name, in_ch = resolve_device(self.input_device_spec, "input")
        out_dev, out_name, out_ch = resolve_device(self.output_device_spec, "output")
        self.input_device_name = in_name
        self.output_device_name = out_name

        self._in_fifo.clear()
        self._out_fifo.clear()
        self._dry_fifo.clear()
        self._delay_line.reset()
        with self._stats_lock:
            self._output_underruns = 0
            self._input_overruns = 0
            self._portaudio_xruns = 0
            self._frames_generated = 0

        # Pre-seed a 2.0-frame startup cushion (80 ms) for zero-crackle playback, while capping
        # _out_fifo at 3.5 frames (140 ms) so transient glitches can never snowball to 350+ ms.
        startup_samples = int(round(2.0 * FRAME_SAMPLES))
        self._out_fifo.push(np.zeros((startup_samples, 2), dtype=np.float32))

        if self._live_style is not None:
            self._live_style.start()

        self._stop_event.clear()
        self._reset_event.clear()

        def _handle_input(indata: np.ndarray) -> None:
            dropped = self._in_fifo.push(indata)
            if dropped > 0:
                with self._stats_lock:
                    self._input_overruns += 1
            with self._params_lock:
                mon = self._params.input_monitor
            if mon > 0.0:
                self._dry_fifo.push(indata)

        def _fill_output(outdata: np.ndarray, frames: int) -> None:
            chunk, missing = self._out_fifo.pop_nowait(frames)
            if missing > 0:
                with self._stats_lock:
                    self._output_underruns += 1
            with self._params_lock:
                mon = self._params.input_monitor
                gain_db = self._params.input_gain_db
            if mon > 0.0:
                dry, _ = self._dry_fifo.pop_nowait(frames)
                in_gain = 10.0 ** (gain_db / 20.0)
                chunk = np.clip(chunk + dry * (in_gain * mon), -1.0, 1.0)
            if out_ch == 1:
                outdata[:, 0] = chunk.mean(axis=1)
            else:
                outdata[:] = chunk[:, :out_ch]

        use_duplex = in_dev == out_dev
        try:
            if use_duplex:
                def duplex_cb(indata, outdata, frames, time_info, status):
                    del time_info
                    if status:
                        with self._stats_lock:
                            self._portaudio_xruns += 1
                    _handle_input(indata)
                    _fill_output(outdata, frames)

                self._duplex_stream = sd.Stream(
                    device=in_dev,
                    samplerate=SAMPLE_RATE,
                    blocksize=0,
                    channels=(in_ch, out_ch),
                    dtype="float32",
                    callback=duplex_cb,
                )
                self._duplex_stream.start()
                lat = self._duplex_stream.latency
                self._hw_latency_ms = float((lat[0] + lat[1]) * 1000.0)
            else:
                def in_cb(indata, frames, time_info, status):
                    del frames, time_info
                    if status:
                        with self._stats_lock:
                            self._portaudio_xruns += 1
                    _handle_input(indata)

                def out_cb(outdata, frames, time_info, status):
                    del time_info
                    if status:
                        with self._stats_lock:
                            self._portaudio_xruns += 1
                    _fill_output(outdata, frames)

                self._in_stream = sd.InputStream(
                    device=in_dev,
                    samplerate=SAMPLE_RATE,
                    blocksize=0,
                    channels=in_ch,
                    dtype="float32",
                    callback=in_cb,
                )
                self._out_stream = sd.OutputStream(
                    device=out_dev,
                    samplerate=SAMPLE_RATE,
                    blocksize=0,
                    channels=out_ch,
                    dtype="float32",
                    callback=out_cb,
                )
                self._in_stream.start()
                self._out_stream.start()
                self._hw_latency_ms = float(
                    (self._in_stream.latency + self._out_stream.latency) * 1000.0
                )
        except Exception:
            self._close_streams()
            if self._live_style is not None:
                self._live_style.stop()
            raise

        logger.info(
            "Live audio started: in=%r (%dch) -> out=%r (%dch), hw_latency=%.1f ms",
            self.input_device_name,
            in_ch,
            self.output_device_name,
            out_ch,
            self._hw_latency_ms,
        )

        self._worker_thread = threading.Thread(
            target=self._inference_loop, name="mrt3-live-worker", daemon=True
        )
        self._worker_thread.start()

    def _close_streams(self) -> None:
        for stream in (self._duplex_stream, self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    logger.exception("Error closing audio stream")
        self._duplex_stream = None
        self._in_stream = None
        self._out_stream = None

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            if not self._worker_thread.is_alive():
                self._worker_thread = None

        if self._live_style is not None:
            self._live_style.stop()

        self._close_streams()

    def _inference_loop(self) -> None:
        enc_state = self.encoder.init_stream_state()
        mod_state = self.engine.init_stream_state()

        with self._params_lock:
            listen_state = "waiting" if self._params.listen_first else "playing"
        countdown_frames = 0

        win_enc_ms: list[float] = []
        win_mod_ms: list[float] = []
        win_tot_ms: list[float] = []
        win_in_blocks: list[np.ndarray] = []
        win_out_blocks: list[np.ndarray] = []
        last_report = time.perf_counter()

        while not self._stop_event.is_set():
            if self._reset_event.is_set():
                self._reset_event.clear()
                enc_state = self.encoder.init_stream_state()
                mod_state = self.engine.init_stream_state()
                self._delay_line.reset()
                if self._live_style is not None:
                    self._live_style.reset()
                with self._params_lock:
                    listen_state = "waiting" if self._params.listen_first else "playing"
                countdown_frames = 0
                logger.info("Stream context reset -> state=%s", listen_state)

            block = self._in_fifo.pop_exact(FRAME_SAMPLES, timeout=0.1)
            if block is None:
                continue

            with self._params_lock:
                p = dataclasses.replace(self._params)
                base_style_12 = list(self._base_style_tokens)
                role_token = self._role_token

            in_gain = 10.0 ** (p.input_gain_db / 20.0)
            gained_in = np.clip(block * in_gain, -1.0, 1.0).astype(np.float32)
            win_in_blocks.append(gained_in)

            if self._live_style is not None:
                self._live_style.push_frame(gained_in)

            if p.paused:
                silence = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
                self._out_fifo.push(silence)
                win_out_blocks.append(silence)
                effective_state = "paused"
                countdown_sec = 0.0
            else:
                if not p.listen_first and listen_state in ("waiting", "counting_in"):
                    listen_state = "playing"
                    countdown_frames = 0

                frame_rms_db = rms_dbfs(gained_in)
                if listen_state == "waiting":
                    if frame_rms_db >= p.listen_threshold_dbfs:
                        countdown_frames = max(0, int(round(p.listen_in_sec * 25.0)))
                        listen_state = "counting_in" if countdown_frames > 0 else "playing"
                        logger.info(
                            "Input detected (%.1f dBFS >= %.1f dBFS) -> %s (%d frames)",
                            frame_rms_db,
                            p.listen_threshold_dbfs,
                            listen_state,
                            countdown_frames,
                        )
                elif listen_state == "counting_in":
                    countdown_frames = max(0, countdown_frames - 1)
                    if countdown_frames == 0:
                        listen_state = "playing"
                        logger.info("Listen-in complete -> dropping in!")

                force_silence = p.drop_out or listen_state in ("waiting", "counting_in")
                effective_state = "dropped_out" if p.drop_out else listen_state
                countdown_sec = countdown_frames / 25.0 if listen_state == "counting_in" else 0.0

                # Blend prompt with Live Input Style ('Mirror'), then apply style_resolution mask
                # (exact order from HelloA2aProcessor.mm:1150-1160).
                if self._live_style is not None and p.live_input_style > 0.0:
                    blended_12 = self._live_style.blend_tokens(
                        base_style_12, p.live_input_style
                    )
                else:
                    blended_12 = base_style_12
                style_tokens = self.engine.mask_style_tokens(
                    blended_12, p.style_resolution
                )

                t0 = time.perf_counter()
                toks, enc_state = self.encoder.encode_stream(
                    gained_in, state=enc_state, flush=False
                )
                t1 = time.perf_counter()

                if toks.shape[0] > 0:
                    cfg_scales = {
                        "musiccoca": p.cfg_musiccoca,
                        "audio": p.cfg_audio,
                        "role": p.cfg_role,
                    }
                    out_block, mod_state = self.engine.step_tokens(
                        toks[0],
                        style_tokens=style_tokens,
                        role_token=role_token,
                        state=mod_state,
                        cfg_scales=cfg_scales,
                        temperature=p.temperature,
                        top_k=p.top_k,
                        dad_alpha=p.dad_alpha,
                        force_silence=force_silence,
                    )
                    t2 = time.perf_counter()

                    if force_silence:
                        dry_out = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
                    else:
                        dry_out = np.clip(out_block * p.output_volume, -1.0, 1.0).astype(
                            np.float32
                        )

                    # Apply live Pocket Offset (`io_offset_frames`) through circular delay line.
                    delayed_out = self._delay_line.process(dry_out, p.io_offset_frames)
                    self._out_fifo.push(delayed_out)
                    win_out_blocks.append(delayed_out)

                    with self._rec_lock:
                        if self._recording and self._rec_samples < MAX_RECORDING_SAMPLES:
                            # Record un-offset model output (content-aligned with 6f lead in stop_recording).
                            self._rec_input.append(gained_in)
                            self._rec_output.append(dry_out)
                            self._rec_samples += FRAME_SAMPLES

                    win_enc_ms.append((t1 - t0) * 1000.0)
                    win_mod_ms.append((t2 - t1) * 1000.0)
                    win_tot_ms.append((t2 - t0) * 1000.0)
                    with self._stats_lock:
                        self._frames_generated += 1

            now = time.perf_counter()
            if now - last_report >= self.metrics_interval_sec:
                elapsed = now - last_report
                last_report = now

                in_cat = (
                    np.concatenate(win_in_blocks, axis=0)
                    if win_in_blocks
                    else np.zeros((1, 2), dtype=np.float32)
                )
                out_cat = (
                    np.concatenate(win_out_blocks, axis=0)
                    if win_out_blocks
                    else np.zeros((1, 2), dtype=np.float32)
                )
                in_peak = float(np.max(np.abs(in_cat)))
                out_peak = float(np.max(np.abs(out_cat)))

                tot_arr = np.asarray(win_tot_ms, dtype=np.float64)
                enc_arr = np.asarray(win_enc_ms, dtype=np.float64)
                mod_arr = np.asarray(win_mod_ms, dtype=np.float64)

                in_q_ms = (self._in_fifo.available / SAMPLE_RATE) * 1000.0
                out_q_ms = (self._out_fifo.available / SAMPLE_RATE) * 1000.0
                offset_ms = max(0.0, float(p.io_offset_frames)) * 40.0
                mean_step = float(tot_arr.mean()) if tot_arr.size else 0.0
                est_lat = 40.0 + self._hw_latency_ms + in_q_ms + mean_step + out_q_ms + offset_ms

                with self._stats_lock:
                    frames_gen = self._frames_generated
                    underruns = self._output_underruns
                    overruns = self._input_overruns
                    xruns = self._portaudio_xruns
                with self._rec_lock:
                    rec_active = self._recording
                    rec_sec = self._rec_samples / SAMPLE_RATE

                metrics = LiveMetrics(
                    running=True,
                    listen_state=effective_state,
                    countdown_sec=countdown_sec,
                    mirror_ready=(
                        self._live_style.has_embedding if self._live_style is not None else False
                    ),
                    mirror_progress_sec=(
                        self._live_style.progress_sec if self._live_style is not None else 0.0
                    ),
                    frames_generated=frames_gen,
                    steps_per_sec=(len(win_tot_ms) / elapsed) if elapsed > 0 else 0.0,
                    encode_ms_mean=float(enc_arr.mean()) if enc_arr.size else 0.0,
                    model_ms_mean=float(mod_arr.mean()) if mod_arr.size else 0.0,
                    step_ms_mean=mean_step,
                    step_ms_p95=float(np.percentile(tot_arr, 95)) if tot_arr.size else 0.0,
                    step_ms_max=float(tot_arr.max()) if tot_arr.size else 0.0,
                    input_dbfs=rms_dbfs(in_cat),
                    input_peak=in_peak,
                    input_peak_dbfs=_peak_dbfs(in_peak),
                    output_dbfs=rms_dbfs(out_cat),
                    output_peak=out_peak,
                    output_peak_dbfs=_peak_dbfs(out_peak),
                    est_latency_ms=est_lat,
                    in_queue_ms=in_q_ms,
                    out_queue_ms=out_q_ms,
                    output_underruns=underruns,
                    input_overruns=overruns,
                    portaudio_xruns=xruns,
                    recording=rec_active,
                    recorded_sec=rec_sec,
                )
                with self._stats_lock:
                    self._last_metrics = metrics
                if self.on_metrics is not None:
                    try:
                        self.on_metrics(metrics)
                    except Exception:
                        logger.exception("on_metrics callback failed")

                win_enc_ms.clear()
                win_mod_ms.clear()
                win_tot_ms.clear()
                win_in_blocks.clear()
                win_out_blocks.clear()
