"""JAX Audio-to-Audio (A2A) engine for Magenta RealTime 3 (`mrt3_base`)."""

from __future__ import annotations

import dataclasses
import functools
import logging
import time

import flax.traverse_util as flaxtu
import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as safetensors_flax
import sequence_layers.jax as sl

from magenta_rt import audio, musiccoca, paths
from magenta_rt.config import (
    DROPOUT_ALPHA_CONSTANT,
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    ROLE,
    ROLE_NAMES,
    SILENT_SPECTROSTREAM_TOKENS,
)
from magenta_rt.jax import depthformer, model as model_configs, spectrostream
from magenta_rt.jax.system import (
    NUM_RESERVED_TOKENS,
    MagentaRTSampler,
    discretize_cfg,
)

from .audio_io import FRAME_SAMPLES, SAMPLE_RATE

logger = logging.getLogger(__name__)

# Matches Google's Mac hello_a2a defaults (HelloA2aProcessor.h).
DEFAULT_CFG_SCALES: dict[str, float] = {
    "musiccoca": 1.4,
    "audio": 0.6,
    "role": 3.6,
}
DEFAULT_DAD_ALPHA: float = 1.0
DEFAULT_STYLE_RESOLUTION: int = 4


@dataclasses.dataclass
class A2AStreamState:
    """Streaming state carried across `MagentaRTA2AJax` calls."""

    model_state: sl.State
    frames_generated: int = 0


@dataclasses.dataclass
class StepStats:
    """Per-frame timing summary."""

    num_frames: int
    total_sec: float
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float
    steps_per_sec: float
    sync_per_frame: bool


def _load_jax_weights(path) -> dict:
    flat_weights = safetensors_flax.load_file(str(path))
    nested_dict = {tuple(k.split("/")): v for k, v in flat_weights.items()}
    return flaxtu.unflatten_dict(nested_dict)


class MagentaRTA2AJax:
    """JAX streaming Audio-to-Audio engine for `mrt3_base`.

    Supports per-frame input audio tokens, style conditioning (masked beyond
    `style_rvq_levels`, defaulting to 4 to match Mac `hello_a2a`), target role,
    CFG-distilled guidance scales, runtime `dad_alpha` (Coherence, defaulting to
    1.0 to match Mac `hello_a2a`), temperature, top-k, and forced silence.
    """

    def __init__(
        self,
        size: str = "mrt3_base",
        checkpoint: str | None = None,
        style_model: musiccoca.MusicCoCa | None = None,
        temperature: float = 1.0,
        top_k: int = 30,
        cfg_scales: dict[str, float] | None = None,
        style_rvq_levels: int | None = DEFAULT_STYLE_RESOLUTION,
        dad_alpha: float = DEFAULT_DAD_ALPHA,
    ) -> None:
        if size != "mrt3_base":
            raise ValueError(f"MagentaRTA2AJax expects size='mrt3_base', got {size!r}")

        self._model = model_configs.get_model_class(size)()
        self._size = size
        self._style_model = style_model or musiccoca.MusicCoCa()

        depthformer_config = self._model.depthformer_config()
        rvq_truncation = self._model.spectrostream.rvq_truncation_level
        self._rvq_depth = rvq_truncation
        spectrostream_config = (
            spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
                rvq_truncation_level=rvq_truncation,
                use_unique_codes=False,
            )
        )
        self._sample_rate = int(spectrostream_config.audio_sample_rate)
        self._sampler = MagentaRTSampler.Config(
            depthformer=depthformer_config,
            spectrostream=spectrostream_config,
        ).make()

        checkpoint_name = checkpoint or f"{size}.safetensors"
        checkpoint_path = paths.resolve_checkpoint(checkpoint_name)
        logger.info("Loading checkpoint: %s", checkpoint_path)
        t_load = time.perf_counter()
        self._params = _load_jax_weights(checkpoint_path)
        num_params = sum(v.size for v in jax.tree.leaves(self._params))
        logger.info(
            "Loaded %s parameters in %.1fs", f"{num_params:,}", time.perf_counter() - t_load
        )

        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.dad_alpha = float(dad_alpha)
        self.cfg_scales = dict(DEFAULT_CFG_SCALES)
        if cfg_scales:
            self.cfg_scales.update(cfg_scales)
        self.style_rvq_levels = style_rvq_levels

        # Precompute channel layout & offsets for fast zero-churn per-frame packing.
        self._input_configs = self._model.input_configs
        self._num_channels = sum(c.rvq_truncation_level for c in self._input_configs)
        offsets: list[int] = []
        self._slices: dict[str, slice] = {}
        self._cfg_slots: list[tuple[int, str, float, int, float]] = []
        cursor = 0
        for cfg in self._input_configs:
            length = cfg.rvq_truncation_level
            self._slices[cfg.key] = slice(cursor, cursor + length)
            offsets.extend([cfg.token_offset] * length)
            if cfg.cfg_scale_keys:
                for i, scale_key in enumerate(cfg.cfg_scale_keys[:length]):
                    self._cfg_slots.append(
                        (
                            cursor + i,
                            scale_key,
                            float(cfg.step),
                            int(cfg.codebook_size - 1),
                            float(cfg.cfg_min),
                        )
                    )
            cursor += length
        self._offsets = np.asarray(offsets, dtype=np.int32)

        # Precompute forced-silence & no-forcing sentinel arrays.
        self._no_forced_output = jnp.full(
            (1, self._rvq_depth),
            depthformer._USE_SAMPLED_OUTPUT_VALUE,
            dtype=jnp.int32,
        )
        silence_unique = (
            np.asarray(SILENT_SPECTROSTREAM_TOKENS[: self._rvq_depth], dtype=np.int32)
            + np.arange(self._rvq_depth, dtype=np.int32) * 1024
            + NUM_RESERVED_TOKENS
        )
        self._forced_silence_output = jnp.asarray(silence_unique[np.newaxis, :], dtype=jnp.int32)

        self.compile_time_sec: float = 0.0
        self._jit_init_state = None
        self._jit_streaming_step = None
        self._compile()

    @property
    def style_model(self) -> musiccoca.MusicCoCa:
        return self._style_model

    def _compile(self) -> None:
        batch_size = 1
        input_channel_spec = jax.ShapeDtypeStruct([self._num_channels], jnp.int32)
        rngs = {
            "params": jax.random.PRNGKey(42),
            "random": jax.random.PRNGKey(0),
        }

        @jax.jit
        def _init_state(params, constants):
            return self._sampler.apply(
                params,
                batch_size,
                input_channel_spec,
                constants=constants,
                training=False,
                rngs=rngs,
                method=self._sampler.get_initial_state,
            )

        @functools.partial(jax.jit, donate_argnums=(3,))
        def _streaming_step(params, cond_values, constants, state):
            x = sl.Sequence.from_values(cond_values)
            step_output, new_state, _ = self._sampler.apply(
                params,
                x=x,
                state=state,
                constants=constants,
                training=False,
                rngs=rngs,
                method=self._sampler.step_with_emits,
            )
            return step_output.values, new_state

        self._jit_init_state = _init_state

        logger.info("AOT-compiling JAX A2A streaming step (with runtime dad_alpha)...")
        t0 = time.perf_counter()
        dummy_cond = jnp.asarray(
            self._pack_conditioning(
                style_tokens=[-1] * MUSICCOCA.rvq_truncation_level,
                audio_tokens=[-1] * INPUT_SPECTROSTREAM.rvq_truncation_level,
                role_token=-1,
                cfg_scales=self.cfg_scales,
            )
        )
        dummy_constants = self._make_constants(
            temperature=self.temperature,
            top_k=self.top_k,
            dad_alpha=self.dad_alpha,
            force_silence=False,
        )
        state = self._jit_init_state(self._params, {})
        self._jit_streaming_step = _streaming_step.lower(
            self._params, dummy_cond, dummy_constants, state
        ).compile()
        self.compile_time_sec = time.perf_counter() - t0
        logger.info("Compilation time: %.1fs", self.compile_time_sec)

    def embed_style(
        self,
        text_or_audio: str | audio.Waveform,
        pool_across_time: bool = True,
        use_mapper: bool = True,
        seed: int = 0,
    ) -> musiccoca.StyleEmbedding:
        result = self._style_model.embed(
            text_or_audio, pool_across_time, use_mapper, seed
        )
        assert not isinstance(result, list)
        return result

    def style_to_tokens(
        self,
        style: musiccoca.StyleEmbedding | np.ndarray | list[int] | None,
        style_rvq_levels: int | None = None,
    ) -> list[int]:
        """Convert style embedding or raw tokens into a length-12 token list with RVQ masking."""
        num_rvq = MUSICCOCA.rvq_truncation_level
        if style is None:
            return [-1] * num_rvq
        if isinstance(style, np.ndarray) and np.issubdtype(style.dtype, np.floating):
            tokens = self._style_model.tokenize(style).tolist()
        else:
            tokens = [int(t) for t in style]
        tokens = (tokens + [-1] * num_rvq)[:num_rvq]
        keep = self.style_rvq_levels if style_rvq_levels is None else style_rvq_levels
        if keep is not None:
            keep = max(0, min(num_rvq, int(keep)))
            if keep < num_rvq:
                tokens[keep:] = [-1] * (num_rvq - keep)
        return tokens

    @staticmethod
    def mask_style_tokens(tokens: list[int], resolution: int) -> list[int]:
        """Mask a 12-level MusicCoCa token list beyond `resolution` (0..12)."""
        num_rvq = MUSICCOCA.rvq_truncation_level
        keep = max(0, min(num_rvq, int(resolution)))
        out = [int(t) for t in (list(tokens) + [-1] * num_rvq)[:num_rvq]]
        if keep < num_rvq:
            out[keep:] = [-1] * (num_rvq - keep)
        return out

    @staticmethod
    def role_to_token(role: str | None) -> int:
        if role is None:
            return -1
        if role not in ROLE_NAMES:
            raise ValueError(f"Unknown role {role!r}; valid roles: {ROLE_NAMES}")
        return ROLE_NAMES.index(role)

    def _pack_conditioning(
        self,
        style_tokens: list[int] | np.ndarray,
        audio_tokens: list[int] | np.ndarray,
        role_token: int,
        cfg_scales: dict[str, float],
    ) -> np.ndarray:
        raw = np.full(self._num_channels, -1, dtype=np.int32)
        raw[self._slices[MUSICCOCA.key]] = style_tokens
        raw[self._slices[INPUT_SPECTROSTREAM.key]] = audio_tokens
        raw[self._slices[ROLE.key]] = role_token
        for idx, scale_key, step, max_bin, min_val in self._cfg_slots:
            raw[idx] = discretize_cfg(
                cfg_scales.get(scale_key, DEFAULT_CFG_SCALES.get(scale_key, 1.0)),
                step,
                max_bin,
                min_val,
            )
        return (raw + self._offsets).reshape(1, 1, self._num_channels)

    def _make_constants(
        self,
        temperature: float,
        top_k: int,
        dad_alpha: float,
        force_silence: bool,
    ) -> dict[str, jax.Array]:
        return {
            "temperature": jnp.array([temperature], dtype=jnp.float32),
            "top_k": jnp.array([top_k], dtype=jnp.int32),
            DROPOUT_ALPHA_CONSTANT: jnp.array([dad_alpha], dtype=jnp.float32),
            depthformer.FORCED_OUTPUT_CONSTANT: (
                self._forced_silence_output if force_silence else self._no_forced_output
            ),
        }

    def init_stream_state(self) -> A2AStreamState:
        return A2AStreamState(
            model_state=self._jit_init_state(self._params, {}),
            frames_generated=0,
        )

    def step_tokens(
        self,
        audio_tokens: np.ndarray | list[int],
        style_tokens: list[int] | np.ndarray,
        role_token: int,
        state: A2AStreamState,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        dad_alpha: float | None = None,
        force_silence: bool = False,
    ) -> tuple[np.ndarray, A2AStreamState]:
        """Run a single 40 ms step and return (1920, 2) float32 stereo audio + new state."""
        scales = self.cfg_scales if cfg_scales is None else {**self.cfg_scales, **cfg_scales}
        temp = self.temperature if temperature is None else float(temperature)
        tk = self.top_k if top_k is None else int(top_k)
        alpha = self.dad_alpha if dad_alpha is None else float(dad_alpha)

        cond = jnp.asarray(
            self._pack_conditioning(style_tokens, audio_tokens, role_token, scales)
        )
        constants = self._make_constants(temp, tk, alpha, force_silence=force_silence)
        out_int16, new_model_state = self._jit_streaming_step(
            self._params, cond, constants, state.model_state
        )
        samples_i16 = np.asarray(jax.device_get(out_int16)[0], dtype=np.int16)
        samples_f32 = samples_i16.astype(np.float32) / 32768.0
        return samples_f32, A2AStreamState(
            model_state=new_model_state,
            frames_generated=state.frames_generated + 1,
        )

    def generate_from_tokens(
        self,
        ss_tokens: np.ndarray,
        style: musiccoca.StyleEmbedding | np.ndarray | list[int] | None = None,
        role: str | None = None,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        dad_alpha: float | None = None,
        style_rvq_levels: int | None = None,
        forced_silence_sec: float = 0.0,
        state: A2AStreamState | None = None,
        sync_per_frame: bool = True,
        warmup_frames: int = 0,
    ) -> tuple[np.ndarray, A2AStreamState, StepStats]:
        """Generate accompaniment frame-by-frame from pre-encoded (T, 8) SpectroStream tokens."""
        tokens_arr = np.asarray(ss_tokens, dtype=np.int32)
        audio_rvq = INPUT_SPECTROSTREAM.rvq_truncation_level
        if tokens_arr.ndim != 2 or tokens_arr.shape[1] < audio_rvq:
            raise ValueError(
                f"Expected ss_tokens shape (T, >={audio_rvq}), got {tokens_arr.shape}"
            )
        tokens_arr = tokens_arr[:, :audio_rvq]
        num_frames = tokens_arr.shape[0]

        style_tokens = self.style_to_tokens(style, style_rvq_levels=style_rvq_levels)
        role_token = self.role_to_token(role)
        scales = self.cfg_scales if cfg_scales is None else {**self.cfg_scales, **cfg_scales}
        temp = self.temperature if temperature is None else float(temperature)
        tk = self.top_k if top_k is None else int(top_k)
        alpha = self.dad_alpha if dad_alpha is None else float(dad_alpha)

        constants_normal = self._make_constants(temp, tk, alpha, force_silence=False)
        constants_silent = self._make_constants(temp, tk, alpha, force_silence=True)

        if warmup_frames > 0:
            w_state = self.init_stream_state()
            w_cond = jnp.asarray(
                self._pack_conditioning(style_tokens, [-1] * audio_rvq, role_token, scales)
            )
            for _ in range(warmup_frames):
                w_out, w_model_state = self._jit_streaming_step(
                    self._params, w_cond, constants_normal, w_state.model_state
                )
                jax.block_until_ready(w_out)
                w_state = A2AStreamState(w_model_state, w_state.frames_generated + 1)

        if state is None:
            state = self.init_stream_state()

        forced_frames = int(round(forced_silence_sec * SAMPLE_RATE / FRAME_SAMPLES))

        packed_frames = np.empty((num_frames, 1, 1, self._num_channels), dtype=np.int32)
        for i in range(num_frames):
            packed_frames[i] = self._pack_conditioning(
                style_tokens, tokens_arr[i], role_token, scales
            )

        frame_times_ms: list[float] = []
        out_chunks: list[np.ndarray] = []
        jax_chunks: list[jax.Array] = []

        t_start = time.perf_counter()
        model_state = state.model_state
        frames_generated = state.frames_generated

        for i in range(num_frames):
            t_step = time.perf_counter()
            cond = jnp.asarray(packed_frames[i])
            consts = constants_silent if frames_generated < forced_frames else constants_normal
            step_out, model_state = self._jit_streaming_step(
                self._params, cond, consts, model_state
            )
            if sync_per_frame:
                chunk_i16 = np.asarray(jax.device_get(step_out)[0], dtype=np.int16)
                out_chunks.append(chunk_i16)
                frame_times_ms.append((time.perf_counter() - t_step) * 1000.0)
            else:
                jax_chunks.append(step_out)
            frames_generated += 1

        if not sync_per_frame and jax_chunks:
            all_i16 = np.asarray(
                jax.device_get(jnp.concatenate(jax_chunks, axis=1))[0], dtype=np.int16
            )
            samples_f32 = all_i16.astype(np.float32) / 32768.0
            total_sec = time.perf_counter() - t_start
            mean_ms = (total_sec / max(num_frames, 1)) * 1000.0
            stats = StepStats(
                num_frames=num_frames,
                total_sec=total_sec,
                mean_ms=mean_ms,
                median_ms=mean_ms,
                p95_ms=mean_ms,
                max_ms=mean_ms,
                steps_per_sec=num_frames / total_sec if total_sec > 0 else 0.0,
                sync_per_frame=False,
            )
        else:
            total_sec = time.perf_counter() - t_start
            if out_chunks:
                all_i16 = np.concatenate(out_chunks, axis=0)
                samples_f32 = all_i16.astype(np.float32) / 32768.0
            else:
                samples_f32 = np.zeros((0, 2), dtype=np.float32)
            ft = np.asarray(frame_times_ms, dtype=np.float64)
            stats = StepStats(
                num_frames=num_frames,
                total_sec=total_sec,
                mean_ms=float(np.mean(ft)) if ft.size else 0.0,
                median_ms=float(np.median(ft)) if ft.size else 0.0,
                p95_ms=float(np.percentile(ft, 95)) if ft.size else 0.0,
                max_ms=float(np.max(ft)) if ft.size else 0.0,
                steps_per_sec=num_frames / total_sec if total_sec > 0 else 0.0,
                sync_per_frame=True,
            )

        new_state = A2AStreamState(
            model_state=model_state,
            frames_generated=frames_generated,
        )
        return samples_f32, new_state, stats
