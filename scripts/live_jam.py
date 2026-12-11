#!/usr/bin/env python3
"""Gate 3: Live PipeWire accompaniment CLI for Magenta RealTime 3 (JAX / Linux).

Use headphones so the microphone/input doesn't pick up the model's output!

Examples:
    # List available PipeWire audio inputs and outputs:
    .venv/bin/python scripts/live_jam.py --list-devices

    # Jam live on default PipeWire mic + headphones (guitar -> bass+drums):
    MAGENTA_HOME=$PWD/home .venv/bin/python scripts/live_jam.py \
        --prompt "warm upright bass and tight drum kit" \
        --role bass+drums \
        --input-gain-db 10

    # Pick specific PipeWire/JACK devices and record the jam:
    MAGENTA_HOME=$PWD/home .venv/bin/python scripts/live_jam.py \
        --input-device "USB PnP" \
        --output-device "pipewire" \
        --prompt "funky electric bass and crisp drums" \
        --role bass+drums \
        --record outputs/live_jam_accomp.wav
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if (ROOT / "home").exists():
    os.environ.setdefault("MAGENTA_HOME", str(ROOT / "home"))

from magenta_rt.config import ROLE_NAMES

from magenta_live.live import LiveJamSession, LiveMetrics, LiveParams, list_audio_devices


def _meter_bar(dbfs: float, width: int = 12) -> str:
    # Map [-60 dBFS, 0 dBFS] -> [0, width]
    norm = max(0.0, min(1.0, (dbfs + 60.0) / 60.0))
    filled = int(round(norm * width))
    return "#" * filled + "-" * (width - filled)


def print_devices() -> None:
    devs = list_audio_devices()
    print("Available PipeWire Input Devices:")
    for d in devs["inputs"]:
        tag = " (default)" if d.is_default else ""
        print(f"  {d.id:36s} | {d.name}{tag} [{d.hostapi}, {d.max_input_channels}ch]")
    print("\nAvailable PipeWire Output Devices:")
    for d in devs["outputs"]:
        tag = " (default)" if d.is_default else ""
        print(f"  {d.id:36s} | {d.name}{tag} [{d.hostapi}, {d.max_output_channels}ch]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live PipeWire Magenta RealTime 3 accompaniment on Linux (JAX)."
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List PipeWire-compatible audio devices and exit.",
    )
    parser.add_argument("--input-device", default=None, help="Input device ('pipewire', 'jack:<name>', index, or substring).")
    parser.add_argument("--output-device", default=None, help="Output device ('pipewire', 'jack:<name>', index, or substring).")
    parser.add_argument("--prompt", default="70s Funk", help="Text style prompt.")
    parser.add_argument(
        "--role",
        default="bass+drums+other",
        choices=list(ROLE_NAMES) + ["none"],
        help="Target accompaniment role (default: bass+drums+other, matching Mac hello_a2a).",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--dad-alpha", type=float, default=1.0, help="Coherence (0.8..1.0; default 1.0 matching Mac hello_a2a).")
    parser.add_argument("--cfg-musiccoca", type=float, default=1.4)
    parser.add_argument("--cfg-audio", type=float, default=0.6)
    parser.add_argument("--cfg-role", type=float, default=3.6)
    parser.add_argument("--style-resolution", type=int, default=4, help="MusicCoCa RVQ levels to keep (0..12; default 4 matching Mac hello_a2a).")
    parser.add_argument("--mirror", type=float, default=0.1, help="Live Input Style Mirror weight (0.0..1.0; default 0.1 matching Mac hello_a2a).")
    parser.add_argument("--input-gain-db", type=float, default=0.0, help="Input gain in dB (default 0 dB matching Mac hello_a2a; raise to +12 dB for quiet mic).")
    parser.add_argument("--output-volume", type=float, default=1.0, help="Output volume scale (0.0..1.5).")
    parser.add_argument("--input-monitor", type=float, default=0.0, help="Optional dry input monitor mix into headphones (0.0..1.0).")
    parser.add_argument("--io-offset-frames", type=float, default=1.5, help="Live Pocket Offset delay in 40 ms frames (0..6; default 1.5 = 60 ms).")
    parser.add_argument("--listen-first", action=argparse.BooleanOptionalAction, default=True, help="Wait silently for playing, then listen-in before dropping in (default: enabled).")
    parser.add_argument("--listen-threshold-dbfs", type=float, default=-34.0, help="RMS dBFS threshold to trigger listen-in (default: -34 dBFS).")
    parser.add_argument("--listen-in-sec", type=float, default=3.0, help="Seconds to listen silently after input is detected (default: 3.0s).")
    parser.add_argument("--duration", type=float, default=None, help="Optional auto-stop duration in seconds (for automated testing).")
    parser.add_argument("--record", type=Path, default=None, help="Optional path to record accompaniment WAV (also writes _input and _mix alongside).")
    args = parser.parse_args()

    if args.list_devices:
        print_devices()
        return

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    role = None if args.role == "none" else args.role
    params = LiveParams(
        prompt=args.prompt,
        preset_id=None,
        role=role,
        temperature=args.temperature,
        top_k=args.top_k,
        dad_alpha=args.dad_alpha,
        cfg_musiccoca=args.cfg_musiccoca,
        cfg_audio=args.cfg_audio,
        cfg_role=args.cfg_role,
        style_resolution=args.style_resolution,
        live_input_style=args.mirror,
        input_gain_db=args.input_gain_db,
        output_volume=args.output_volume,
        input_monitor=args.input_monitor,
        io_offset_frames=args.io_offset_frames,
        listen_first=args.listen_first,
        listen_threshold_dbfs=args.listen_threshold_dbfs,
        listen_in_sec=args.listen_in_sec,
    )

    def _on_metrics(m: LiveMetrics) -> None:
        in_bar = _meter_bar(m.input_dbfs)
        out_bar = _meter_bar(m.output_dbfs)
        state_tag = (
            f"COUNT {m.countdown_sec:.1f}s"
            if m.listen_state == "counting_in"
            else m.listen_state.upper()
        )
        print(
            f"[{state_tag:10s}] "
            f"IN [{in_bar}] {m.input_dbfs:5.1f} dBFS | "
            f"OUT [{out_bar}] {m.output_dbfs:5.1f} dBFS | "
            f"{m.steps_per_sec:4.1f} st/s ({m.step_ms_mean:4.1f} ms avg, {m.step_ms_p95:4.1f} p95) | "
            f"lat ~{m.est_latency_ms:4.0f} ms | "
            f"underrun={m.output_underruns} overrun={m.input_overruns} xrun={m.portaudio_xruns}",
            flush=True,
        )

    session = LiveJamSession(
        params=params,
        input_device=args.input_device,
        output_device=args.output_device,
        on_metrics=_on_metrics,
        metrics_interval_sec=1.0,
    )

    stop_requested = False

    def _sig_handler(signum, frame):
        nonlocal stop_requested
        del signum, frame
        stop_requested = True

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    print("Loading & compiling MRT3 + streaming SpectroStream encoder (~20s)...", flush=True)
    session.start()
    if args.record is not None:
        session.start_recording()

    print(
        f"\nLIVE JAMMING STARTED (Ctrl-C to stop)\n"
        f"  Input : {session.input_device_name} (gain {params.input_gain_db:+.1f} dB)\n"
        f"  Output: {session.output_device_name} (vol {params.output_volume:.2f})\n"
        f"  Style : prompt={params.prompt!r}, role={params.role!r}, "
        f"cfg=({params.cfg_musiccoca}/{params.cfg_audio}/{params.cfg_role}), "
        f"temp={params.temperature}, top_k={params.top_k}\n"
        f"  Tip   : Use headphones! Target input RMS around -28 to -18 dBFS.\n",
        flush=True,
    )

    t0 = time.monotonic()
    try:
        while not stop_requested:
            if args.duration is not None and (time.monotonic() - t0) >= args.duration:
                break
            time.sleep(0.1)
    finally:
        if args.record is not None:
            stem = args.record.with_suffix("")
            rec_info = session.stop_recording(
                output_path=args.record,
                input_path=Path(f"{stem}_input.wav"),
                mix_path=Path(f"{stem}_mix.wav"),
            )
            print(f"\nRecorded {rec_info['duration_sec']:.1f}s -> {rec_info}", flush=True)
        session.stop()
        print("Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
