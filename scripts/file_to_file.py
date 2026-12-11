#!/usr/bin/env python3
"""Gate 1: File-to-file accompaniment on JAX (`mrt3_base`).

Encodes an input WAV with the JAX SpectroStream encoder and feeds the 8-level
RVQ tokens frame-by-frame into `mrt3_base` with style, role, and guidance.
Optionally also runs a masked-input baseline (same style/role/seed/duration,
audio input tokens set to -1) and saves aligned stereo mixes for A/B listening.

Example:
    MAGENTA_HOME=$PWD/home .venv/bin/python scripts/file_to_file.py \
        test_audio/chord_groove_120bpm.wav \
        -o outputs/gate1_accomp.wav \
        --prompt "upright bass and jazz brush drums" \
        --role bass+drums \
        --baseline-out outputs/gate1_masked_baseline.wav \
        --mix-out outputs/gate1_mix_split.wav
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Ensure repo root is importable when invoked as `python scripts/file_to_file.py`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if (ROOT / "home").exists():
    os.environ.setdefault("MAGENTA_HOME", str(ROOT / "home"))

import numpy as np

from magenta_rt.config import INPUT_SPECTROSTREAM, ROLE_NAMES

from magenta_live.audio_io import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    load_audio,
    make_comparison_mix,
    rms_dbfs,
    write_wav,
)
from magenta_live.encoder import JaxSpectroStreamEncoder
from magenta_live.engine import MagentaRTA2AJax


def _print_stats(label: str, stats) -> None:
    mode = "sync/frame" if stats.sync_per_frame else "batched"
    print(
        f"[{label}] {stats.num_frames} frames ({stats.num_frames / 25.0:.1f}s audio) "
        f"in {stats.total_sec:.2f}s -> {stats.steps_per_sec:.2f} steps/s "
        f"(mean {stats.mean_ms:.2f} ms, median {stats.median_ms:.2f} ms, "
        f"p95 {stats.p95_ms:.2f} ms, max {stats.max_ms:.2f} ms) [{mode}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="File-to-file Magenta RealTime 3 accompaniment on JAX."
    )
    parser.add_argument("input_wav", type=Path, help="Input WAV file to accompany.")
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="Output accompaniment WAV path."
    )
    parser.add_argument("--prompt", type=str, default="upright bass", help="Text style prompt.")
    parser.add_argument(
        "--role",
        type=str,
        default="bass",
        choices=list(ROLE_NAMES) + ["none"],
        help="Target accompaniment role (or 'none' to mask role).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--cfg-musiccoca", type=float, default=1.4)
    parser.add_argument("--cfg-audio", type=float, default=0.6)
    parser.add_argument("--cfg-role", type=float, default=3.6)
    parser.add_argument(
        "--style-rvq-levels",
        type=int,
        default=6,
        help="Style RVQ levels to keep (rest masked; default 6 per MRT3 spec).",
    )
    parser.add_argument(
        "--forced-silence-sec",
        type=float,
        default=0.0,
        help="Optional forced silence duration at stream start (seconds).",
    )
    parser.add_argument(
        "--input-gain-db",
        type=float,
        default=0.0,
        help="Optional gain in dB applied to input audio before encoding.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional max duration in seconds (default: whole input file).",
    )
    parser.add_argument(
        "--mask-input",
        action="store_true",
        help="Mask input audio tokens (-1) for the primary output.",
    )
    parser.add_argument(
        "--baseline-out",
        type=Path,
        default=None,
        help="Also generate a masked-input baseline WAV with identical settings.",
    )
    parser.add_argument(
        "--mix-out",
        type=Path,
        default=None,
        help="Write a stereo split comparison mix (input L, accompaniment R) aligned by --io-offset-frames.",
    )
    parser.add_argument(
        "--blend-out",
        type=Path,
        default=None,
        help="Write a stereo blended mix (input + accompaniment) aligned by --io-offset-frames.",
    )
    parser.add_argument(
        "--baseline-mix-out",
        type=Path,
        default=None,
        help="Write a stereo split mix of input L + masked-baseline R for A/B listening.",
    )
    parser.add_argument(
        "--io-offset-frames",
        type=int,
        default=7,
        help=(
            "Frames to delay accompaniment when mixing against input "
            "(default 7 = 280 ms for whole-file layer encoding: 8 frames trained "
            "anticipation minus 1 frame decoder lookahead; use 6 for step-encoded audio)."
        ),
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=5,
        help="Disposable warmup frames before timing (default 5).",
    )
    parser.add_argument(
        "--no-sync-per-frame",
        action="store_true",
        help="Do not copy each frame to host inside the loop (measures queued throughput).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    role = None if args.role == "none" else args.role
    cfg_scales = {
        "musiccoca": args.cfg_musiccoca,
        "audio": args.cfg_audio,
        "role": args.cfg_role,
    }

    # 1. Load input audio
    input_samples = load_audio(args.input_wav)
    if args.duration is not None:
        max_frames = int(round(args.duration * SAMPLE_RATE / FRAME_SAMPLES))
        input_samples = input_samples[: max_frames * FRAME_SAMPLES]
    if args.input_gain_db != 0.0:
        gain = 10.0 ** (args.input_gain_db / 20.0)
        input_samples = np.clip(input_samples * gain, -1.0, 1.0).astype(np.float32)

    num_frames = input_samples.shape[0] // FRAME_SAMPLES
    print(
        f"Loaded {args.input_wav}: {num_frames} frames ({num_frames / 25.0:.2f}s), "
        f"RMS={rms_dbfs(input_samples):.1f} dBFS"
    )

    # 2. Encode input audio with JAX SpectroStream encoder
    encoder = JaxSpectroStreamEncoder(num_rvq=INPUT_SPECTROSTREAM.rvq_truncation_level)
    t_enc = time.perf_counter()
    ss_tokens = encoder.encode_file(input_samples)
    enc_sec = time.perf_counter() - t_enc
    print(
        f"Encoded {ss_tokens.shape[0]} frames -> shape {ss_tokens.shape} "
        f"in {enc_sec:.2f}s (includes JIT compile on first call)"
    )

    # Second call timing (post-JIT)
    t_enc2 = time.perf_counter()
    _ = encoder.encode_file(input_samples)
    enc_sec2 = time.perf_counter() - t_enc2
    print(f"Encoded whole file (post-JIT): {enc_sec2 * 1000:.1f} ms ({num_frames / enc_sec2:.1f} frames/s)")

    # 3. Initialize JAX MRT3 A2A engine
    engine = MagentaRTA2AJax(
        size="mrt3_base",
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_scales=cfg_scales,
        style_rvq_levels=args.style_rvq_levels,
    )
    style_emb = engine.embed_style(args.prompt, use_mapper=True)
    style_tokens = engine.style_to_tokens(style_emb)
    print(
        f"Conditioning: prompt={args.prompt!r} (tokens={style_tokens}), "
        f"role={role!r}, cfg={cfg_scales}, temp={args.temperature}, top_k={args.top_k}"
    )

    # 4. Generate accompaniment (or masked if --mask-input)
    tokens_to_feed = (
        np.full_like(ss_tokens, -1) if args.mask_input else ss_tokens
    )
    out_samples, _, stats = engine.generate_from_tokens(
        tokens_to_feed,
        style=style_tokens,
        role=role,
        cfg_scales=cfg_scales,
        temperature=args.temperature,
        top_k=args.top_k,
        forced_silence_sec=args.forced_silence_sec,
        sync_per_frame=not args.no_sync_per_frame,
        warmup_frames=args.warmup_frames,
    )
    _print_stats("masked" if args.mask_input else "input-conditioned", stats)
    write_wav(args.output, out_samples)
    print(f"Wrote {args.output} (RMS={rms_dbfs(out_samples):.1f} dBFS)")

    if args.mix_out is not None:
        mix = make_comparison_mix(
            input_samples, out_samples, io_offset_frames=args.io_offset_frames, mode="split"
        )
        write_wav(args.mix_out, mix)
        print(f"Wrote L=input / R=accomp mix: {args.mix_out}")

    if args.blend_out is not None:
        blend = make_comparison_mix(
            input_samples, out_samples, io_offset_frames=args.io_offset_frames, mode="blend"
        )
        write_wav(args.blend_out, blend)
        print(f"Wrote stereo blend mix: {args.blend_out}")

    # 5. Optional masked-input baseline for A/B comparison
    if args.baseline_out is not None:
        masked_tokens = np.full_like(ss_tokens, -1)
        base_samples, _, base_stats = engine.generate_from_tokens(
            masked_tokens,
            style=style_tokens,
            role=role,
            cfg_scales=cfg_scales,
            temperature=args.temperature,
            top_k=args.top_k,
            forced_silence_sec=args.forced_silence_sec,
            sync_per_frame=not args.no_sync_per_frame,
            warmup_frames=0,
        )
        _print_stats("masked-baseline", base_stats)
        write_wav(args.baseline_out, base_samples)
        print(f"Wrote {args.baseline_out} (RMS={rms_dbfs(base_samples):.1f} dBFS)")

        if args.baseline_mix_out is not None:
            bmix = make_comparison_mix(
                input_samples, base_samples, io_offset_frames=args.io_offset_frames, mode="split"
            )
            write_wav(args.baseline_mix_out, bmix)
            print(f"Wrote L=input / R=masked-baseline mix: {args.baseline_mix_out}")


if __name__ == "__main__":
    main()
