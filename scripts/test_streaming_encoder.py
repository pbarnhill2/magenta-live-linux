#!/usr/bin/env python3
"""Gate 2 verification: streaming 40 ms JAX SpectroStream encoder parity & speed.

Checks:
1. Chunked 40 ms `step` encoding matches whole-file `layer` encoding token-for-token
   across:
   - Pure silence (also checked against `SILENT_SPECTROSTREAM_TOKENS[:8]`)
   - `test_audio/ep_chords_120bpm_Am.wav` (400 frames / 16 s)
   - `test_audio/acoustic_guitar_preset.wav` (150 frames / 6 s, real audio)
   - Synthetic multi-signal clip (tones + chirp + noise bursts + silence, 200 frames / 8 s)
2. Arbitrary streaming chunk sizes (512, 1000, 1920, 4800 samples) give bit-identical
   tokens to whole-file encoding.
3. Combined per-frame live step benchmark: `encode_step` (40 ms audio -> 8 RVQ tokens)
   + `MagentaRTA2AJax.step_tokens` (24 conditioning tokens -> 40 ms stereo audio +
   host sync) stays well below the 40 ms (25 steps/s) real-time budget.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if (ROOT / "home").exists():
    os.environ.setdefault("MAGENTA_HOME", str(ROOT / "home"))

import numpy as np

from magenta_rt.config import INPUT_SPECTROSTREAM, SILENT_SPECTROSTREAM_TOKENS

from magenta_live.audio_io import FRAME_SAMPLES, SAMPLE_RATE, load_audio
from magenta_live.encoder import JaxSpectroStreamEncoder
from magenta_live.engine import MagentaRTA2AJax


def make_complex_test_audio(num_frames: int = 200) -> np.ndarray:
    """Deterministic stereo clip: tones, chirp, noise bursts, and a silent section."""
    rng = np.random.default_rng(0)
    num_samples = num_frames * FRAME_SAMPLES
    t = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
    tones = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 1760 * t)
    chirp = 0.2 * np.sin(2 * np.pi * (50 + 4000 * t / t[-1]) * t)
    noise = rng.normal(0.0, 0.1, num_samples) * (np.sin(2 * np.pi * 0.5 * t) > 0.3)
    left = tones + noise
    right = chirp + 0.5 * noise
    audio = np.stack([left, right], axis=1).astype(np.float32)
    audio[num_samples // 3 : num_samples // 3 + num_samples // 6] = 0.0
    return audio


def check_parity(encoder: JaxSpectroStreamEncoder, name: str, audio: np.ndarray) -> bool:
    num_frames = audio.shape[0] // FRAME_SAMPLES
    whole = encoder.encode_file(audio)
    streamed = encoder.encode_file_streaming(audio)

    assert whole.shape == streamed.shape == (num_frames, encoder.num_rvq), (
        f"{name}: shape mismatch whole={whole.shape} streamed={streamed.shape}"
    )
    mismatches = int(np.sum(whole != streamed))
    frame_exact = int(np.sum(np.all(whole == streamed, axis=1)))
    ok = mismatches == 0
    print(
        f"[parity] {name:20s} ({num_frames:3d} frames): "
        f"frames={frame_exact}/{num_frames}, tokens={whole.size - mismatches}/{whole.size} "
        f"({'EXACT' if ok else 'MISMATCH'})"
    )
    if not ok:
        idx = np.argwhere(whole != streamed)
        for f_i, q_i in idx[:8]:
            print(f"    frame={f_i}, rvq={q_i}: layer={whole[f_i, q_i]} step={streamed[f_i, q_i]}")
    return ok


def check_chunk_sizes(encoder: JaxSpectroStreamEncoder, audio: np.ndarray) -> bool:
    ref = encoder.encode_file(audio)
    all_ok = True
    for chunk_size in (512, 1000, 1920, 4800):
        state = encoder.init_stream_state()
        parts: list[np.ndarray] = []
        for pos in range(0, audio.shape[0], chunk_size):
            toks, state = encoder.encode_stream(audio[pos : pos + chunk_size], state=state, flush=False)
            if toks.shape[0] > 0:
                parts.append(toks)
        toks, state = encoder.encode_stream(np.zeros((0, 2), dtype=np.float32), state=state, flush=True)
        if toks.shape[0] > 0:
            parts.append(toks)
        got = np.concatenate(parts, axis=0)
        ok = np.array_equal(ref, got)
        all_ok = all_ok and ok
        print(
            f"[chunks] size={chunk_size:4d} samples: shape={got.shape}, "
            f"exact_match={ok} ({int(np.sum(ref == got))}/{ref.size} tokens)"
        )
    return all_ok


def benchmark_combined(
    encoder: JaxSpectroStreamEncoder,
    audio: np.ndarray,
    prompt: str = "warm upright bass and tight drum kit",
    role: str = "bass+drums",
) -> dict:
    engine = MagentaRTA2AJax(size="mrt3_base")
    style_emb = engine.embed_style(prompt, use_mapper=True)
    style_tokens = engine.style_to_tokens(style_emb)
    role_token = engine.role_to_token(role)

    # Disposable warmup (5 frames) for both encoder and model together.
    w_enc = encoder.init_stream_state()
    w_mod = engine.init_stream_state()
    zero = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
    for _ in range(5):
        toks, w_enc = encoder.encode_stream(zero, state=w_enc, flush=False)
        if toks.shape[0] > 0:
            _, w_mod = engine.step_tokens(toks[0], style_tokens, role_token, w_mod)

    # Now time the real live per-frame loop on all frames of `audio`.
    num_frames = audio.shape[0] // FRAME_SAMPLES
    enc_state = encoder.init_stream_state()
    mod_state = engine.init_stream_state()

    enc_ms: list[float] = []
    mod_ms: list[float] = []
    total_ms: list[float] = []
    out_frames = 0

    t_wall_start = time.perf_counter()
    for i in range(num_frames):
        chunk = audio[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
        t0 = time.perf_counter()
        toks, enc_state = encoder.encode_stream(chunk, state=enc_state, flush=False)
        t1 = time.perf_counter()
        if toks.shape[0] > 0:
            _, mod_state = engine.step_tokens(toks[0], style_tokens, role_token, mod_state)
            t2 = time.perf_counter()
            enc_ms.append((t1 - t0) * 1000.0)
            mod_ms.append((t2 - t1) * 1000.0)
            total_ms.append((t2 - t0) * 1000.0)
            out_frames += 1
    wall_sec = time.perf_counter() - t_wall_start

    e = np.asarray(enc_ms)
    m = np.asarray(mod_ms)
    tot = np.asarray(total_ms)
    sps = out_frames / (tot.sum() / 1000.0)

    print("\n=== Combined live step benchmark (40 ms encode + MRT3 step + host sync) ===")
    print(f"Frames processed: {out_frames} (input {num_frames} frames, 1-frame prime)")
    print(
        f"  Encoder step : mean={e.mean():.2f} ms, median={np.median(e):.2f} ms, "
        f"p95={np.percentile(e, 95):.2f} ms, max={e.max():.2f} ms"
    )
    print(
        f"  MRT3 step    : mean={m.mean():.2f} ms, median={np.median(m):.2f} ms, "
        f"p95={np.percentile(m, 95):.2f} ms, max={m.max():.2f} ms"
    )
    print(
        f"  Combined     : mean={tot.mean():.2f} ms, median={np.median(tot):.2f} ms, "
        f"p95={np.percentile(tot, 95):.2f} ms, max={tot.max():.2f} ms -> "
        f"{sps:.2f} steps/s (budget: 40.00 ms / 25.00 steps/s, headroom: {40.0 - tot.mean():.2f} ms)"
    )
    print(f"  Total wall   : {wall_sec:.2f}s for {num_frames / 25.0:.1f}s audio")
    return {
        "out_frames": out_frames,
        "enc_mean_ms": float(e.mean()),
        "mod_mean_ms": float(m.mean()),
        "tot_mean_ms": float(tot.mean()),
        "tot_median_ms": float(np.median(tot)),
        "tot_p95_ms": float(np.percentile(tot, 95)),
        "tot_max_ms": float(tot.max()),
        "steps_per_sec": float(sps),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    encoder = JaxSpectroStreamEncoder(
        num_rvq=INPUT_SPECTROSTREAM.rvq_truncation_level,
        compile_step=True,
        fp32_highest_precision=True,
    )

    silence = np.zeros((20 * FRAME_SAMPLES, 2), dtype=np.float32)
    ep = load_audio(ROOT / "test_audio" / "ep_chords_120bpm_Am.wav")
    guitar = load_audio(ROOT / "test_audio" / "acoustic_guitar_preset.wav")
    complex_clip = make_complex_test_audio(200)

    all_ok = True
    all_ok &= check_parity(encoder, "silence", silence)
    # Also verify steady-state silence matches canonical SILENT_SPECTROSTREAM_TOKENS[:8].
    sil_toks = encoder.encode_file_streaming(silence)
    sil_expected = np.asarray(SILENT_SPECTROSTREAM_TOKENS[:8], dtype=np.int32)
    sil_ok = bool(np.all(sil_toks[-5:] == sil_expected))
    print(f"[silence] steady-state matches SILENT_SPECTROSTREAM_TOKENS[:8]: {sil_ok}")
    all_ok &= sil_ok

    all_ok &= check_parity(encoder, "ep_chords_120bpm", ep)
    all_ok &= check_parity(encoder, "acoustic_guitar", guitar)
    all_ok &= check_parity(encoder, "tones_chirp_noise", complex_clip)
    all_ok &= check_chunk_sizes(encoder, guitar)

    if not all_ok:
        raise SystemExit("FAIL: streaming encoder parity check failed!")

    stats = benchmark_combined(encoder, ep)
    if stats["steps_per_sec"] <= 25.0:
        raise SystemExit(
            f"FAIL: combined speed {stats['steps_per_sec']:.2f} steps/s <= 25 steps/s!"
        )
    print("\nPASS: Gate 2 streaming encoder parity & combined live-step speed verified.")


if __name__ == "__main__":
    main()
