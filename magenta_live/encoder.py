"""JAX SpectroStream encoder (48 kHz stereo audio -> 8 RVQ tokens @ 25 Hz).

Supports both whole-file (`encode_file`, using SequenceLayers `.layer`) and
real-time 40 ms streaming (`encode_step` / `encode_stream`, using `.step`).

All encoder convolutions run with `jax.default_matmul_precision('highest')`
(true FP32, disabling TF32) so chunked 40 ms streaming matches whole-file
encoding bit-for-bit across RVQ quantization boundaries while taking ~1.8 ms
per 40 ms frame on an RTX 4090.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from pathlib import Path

import flax.linen as nn
import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as safetensors_flax
import sequence_layers.jax as sl

from magenta_rt import paths
from magenta_rt.config import INPUT_SPECTROSTREAM
from magenta_rt.jax import spectrostream

from .audio_io import FRAME_SAMPLES

logger = logging.getLogger(__name__)


def _load_nested_safetensors(path: Path) -> dict:
    flat = safetensors_flax.load_file(str(path))
    return flaxtu.unflatten_dict({tuple(k.split("/")): v for k, v in flat.items()})


@dataclasses.dataclass
class EncoderStreamState:
    """Streaming state carried across `JaxSpectroStreamEncoder.encode_stream` calls."""

    layer_state: sl.State
    pending_samples: np.ndarray | None = None
    # The step encoder emits frame N's tokens at step N + 1 due to reverse-causal STFT,
    # so the very first step output is stale and discarded.
    primed: bool = False


class _StereoSpectroStreamEncoderModule(nn.Module):
    """Flax wrapper for SpectroStream encoder + RVQ quantizer with stereo STFT spec."""

    config: spectrostream.SpectroStream.Config

    def setup(self) -> None:
        # Upstream `spectrostream_stft_config` sets expected_input_spec=(481,) (mono)
        # while the MLX port passes `validate_input_spec=False`. Setting the stereo
        # input shape `(fft_length // 2 + 1, num_channels // 2)` lets sequence_layers
        # validate stereo 48 kHz waveforms cleanly in JAX.
        stft_cfg = self.config.stft
        num_audio_channels = self.config.num_channels // 2
        fixed_lambda = dataclasses.replace(
            stft_cfg.layers[1],
            expected_input_spec=sl.ShapeDType(
                (self.config.stft_fft_length // 2 + 1, num_audio_channels),
                jnp.complex64,
            ),
        )
        self.stft = dataclasses.replace(
            stft_cfg,
            layers=[stft_cfg.layers[0], fixed_lambda, stft_cfg.layers[2]],
        ).make()
        self.encoder = self.config.encoder.make()
        self.quantizer = self.config.quantizer.make()
        self.waveform_to_codes_layer = sl.SerialModules(
            (
                self.stft,
                self.encoder,
                self.quantizer.embeddings_to_codes_layer,
            )
        )

    def encode_layer(self, waveform: sl.Sequence) -> sl.Sequence:
        return self.waveform_to_codes_layer.layer(waveform, training=False)

    def get_initial_state(
        self, batch_size: int, input_spec: sl.ChannelSpec
    ) -> sl.State:
        return self.waveform_to_codes_layer.get_initial_state(
            batch_size, input_spec, training=False
        )

    def encode_step(
        self, waveform: sl.Sequence, state: sl.State
    ) -> tuple[sl.Sequence, sl.State]:
        return self.waveform_to_codes_layer.step(waveform, state, training=False)


class JaxSpectroStreamEncoder:
    """Encodes 48 kHz stereo float32 audio into SpectroStream RVQ tokens in JAX."""

    def __init__(
        self,
        num_rvq: int = INPUT_SPECTROSTREAM.rvq_truncation_level,
        encoder_weights_path: Path | str | None = None,
        quantizer_weights_path: Path | str | None = None,
        compile_step: bool = True,
        fp32_highest_precision: bool = True,
    ) -> None:
        self.num_rvq = int(num_rvq)
        self._fp32_highest = bool(fp32_highest_precision)
        enc_path = (
            Path(encoder_weights_path)
            if encoder_weights_path is not None
            else paths.resolve_encoder_weights()
        )
        quant_path = (
            Path(quantizer_weights_path)
            if quantizer_weights_path is not None
            else paths.spectrostream_dir() / "quantizer.safetensors"
        )

        self._config = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=12,
            encoded_truncation_level=self.num_rvq,
            use_unique_codes=False,
        )
        self._module = _StereoSpectroStreamEncoderModule(self._config)

        logger.info("Loading SpectroStream encoder weights: %s", enc_path)
        enc_params = _load_nested_safetensors(enc_path)
        logger.info("Loading SpectroStream quantizer weights: %s", quant_path)
        quant_params = _load_nested_safetensors(quant_path)

        self._params = {
            "params": {
                "encoder": enc_params["params"]["encoder"],
                "quantizer": quant_params["params"]["soundstream"]["quantizer"],
            }
        }

        input_spec = sl.ChannelSpec(shape=(2,), dtype=jnp.float32)

        @jax.jit
        def _encode_layer_jit(params, wav_array):
            seq = sl.Sequence.from_values(wav_array)
            if self._fp32_highest:
                with jax.default_matmul_precision("highest"):
                    codes = self._module.apply(
                        params, seq, method=self._module.encode_layer
                    )
            else:
                codes = self._module.apply(
                    params, seq, method=self._module.encode_layer
                )
            return codes.values

        @jax.jit
        def _init_step_state_jit(params):
            return self._module.apply(
                params, 1, input_spec, method=self._module.get_initial_state
            )

        @functools.partial(jax.jit, donate_argnums=(2,))
        def _encode_step_jit(params, chunk_array, state):
            seq = sl.Sequence.from_values(chunk_array)
            if self._fp32_highest:
                with jax.default_matmul_precision("highest"):
                    codes, new_state = self._module.apply(
                        params, seq, state, method=self._module.encode_step
                    )
            else:
                codes, new_state = self._module.apply(
                    params, seq, state, method=self._module.encode_step
                )
            return codes.values, new_state

        self._encode_layer_jit = _encode_layer_jit
        self._init_step_state_jit = _init_step_state_jit
        self._encode_step_fn = _encode_step_jit
        self._compiled_step = None
        self.step_compile_time_sec: float = 0.0

        if compile_step:
            self.compile_step()

    def compile_step(self) -> None:
        """AOT-compile the 40 ms streaming step function."""
        if self._compiled_step is not None:
            return
        t0 = time.perf_counter()
        dummy = jnp.zeros((1, FRAME_SAMPLES, 2), dtype=jnp.float32)
        init_state = self._init_step_state_jit(self._params)
        self._compiled_step = self._encode_step_fn.lower(
            self._params, dummy, init_state
        ).compile()
        self.step_compile_time_sec = time.perf_counter() - t0
        logger.info("Compiled SpectroStream step encoder in %.2fs", self.step_compile_time_sec)

    def init_stream_state(self) -> EncoderStreamState:
        """Create a fresh streaming encoder state."""
        return EncoderStreamState(
            layer_state=self._init_step_state_jit(self._params),
            pending_samples=None,
            primed=False,
        )

    def encode_file(self, samples: np.ndarray) -> np.ndarray:
        """Encode a whole (num_samples, 2) float32 48 kHz track into (num_frames, num_rvq) int32."""
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected stereo audio (N, 2), got shape {arr.shape}")
        num_frames = arr.shape[0] // FRAME_SAMPLES
        if num_frames == 0:
            return np.zeros((0, self.num_rvq), dtype=np.int32)
        arr = arr[: num_frames * FRAME_SAMPLES]
        wav = jnp.asarray(arr[np.newaxis, :, :], dtype=jnp.float32)
        codes = self._encode_layer_jit(self._params, wav)
        return np.asarray(jax.device_get(codes)[0], dtype=np.int32)

    def encode_step_raw(
        self, chunk: np.ndarray, layer_state: sl.State
    ) -> tuple[np.ndarray, sl.State]:
        """Run one raw 40 ms step on a (1920, 2) float32 chunk.

        Note: returns the raw step output (1-frame delayed: step N+1 emits frame N's
        codes; step 0's output is stale). For primed streaming use `encode_stream`.
        """
        if self._compiled_step is None:
            self.compile_step()
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.shape != (FRAME_SAMPLES, 2):
            raise ValueError(
                f"Expected chunk shape ({FRAME_SAMPLES}, 2), got {arr.shape}"
            )
        codes_jax, new_state = self._compiled_step(
            self._params, jnp.asarray(arr[np.newaxis, :, :]), layer_state
        )
        codes_np = np.asarray(jax.device_get(codes_jax)[0, 0], dtype=np.int32)
        return codes_np, new_state

    def encode_step_raw_device(
        self, chunk: np.ndarray | jax.Array, layer_state: sl.State
    ) -> tuple[jax.Array, sl.State]:
        """Run one raw 40 ms step and keep the (num_rvq,) int32 tokens on device."""
        if self._compiled_step is None:
            self.compile_step()
        arr = jnp.asarray(chunk, dtype=jnp.float32)
        if arr.ndim == 2:
            arr = arr[jnp.newaxis, :, :]
        codes_jax, new_state = self._compiled_step(self._params, arr, layer_state)
        return codes_jax[0, 0], new_state

    def encode_stream(
        self,
        samples: np.ndarray,
        state: EncoderStreamState | None = None,
        flush: bool = False,
    ) -> tuple[np.ndarray, EncoderStreamState]:
        """Encode an arbitrary-length chunk of 48 kHz audio (mono or stereo) in streaming mode.

        Leftover samples (< 1920) are buffered in `state.pending_samples`.
        The first raw step primes the 1-frame STFT lookback and is discarded,
        matching `MagentaRTSystemA2AMlxfn._encode_stream`.

        If `flush=True` (end of file), feeds one trailing silent frame to emit
        the final real frame's tokens so total emitted frames match `encode_file`.
        """
        if state is None:
            state = self.init_stream_state()
        else:
            state = dataclasses.replace(state)

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = np.concatenate([arr, arr], axis=1)
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected mono or stereo audio, got shape {arr.shape}")

        if state.pending_samples is not None and state.pending_samples.shape[0] > 0:
            arr = np.concatenate([state.pending_samples, arr], axis=0)

        num_frames = arr.shape[0] // FRAME_SAMPLES
        state.pending_samples = arr[num_frames * FRAME_SAMPLES :].copy()

        emitted: list[np.ndarray] = []
        layer_state = state.layer_state
        primed = state.primed

        for i in range(num_frames):
            chunk = arr[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            codes, layer_state = self.encode_step_raw(chunk, layer_state)
            if primed:
                emitted.append(codes)
            else:
                primed = True

        if flush and primed:
            zero_chunk = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
            codes, layer_state = self.encode_step_raw(zero_chunk, layer_state)
            emitted.append(codes)

        state.layer_state = layer_state
        state.primed = primed

        if not emitted:
            return np.zeros((0, self.num_rvq), dtype=np.int32), state
        return np.stack(emitted, axis=0), state

    def encode_file_streaming(self, samples: np.ndarray) -> np.ndarray:
        """Encode a full stereo track frame-by-frame (40 ms chunks) with end-of-file flush."""
        tokens, _ = self.encode_stream(samples, state=None, flush=True)
        return tokens
