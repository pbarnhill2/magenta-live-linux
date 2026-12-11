#!/usr/bin/env python3
"""Generate a clean musical test input WAV (48 kHz stereo) for Gate 1 evaluation.

Creates a 16-second (400-frame) 120 BPM rhythmic electric-piano / plucked chord
progression in A minor (Am -> F -> C -> G, 1 bar each, 2 cycles = 16 s) with
clear beat accents and harmonic changes, scaled to ~ -24 dBFS RMS so MRT3 can
hear tempo and harmony cleanly.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from magenta_live.audio_io import FRAME_SAMPLES, SAMPLE_RATE, rms_dbfs, write_wav


def midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def synth_ep_note(freq: float, dur_sec: float, sr: int = SAMPLE_RATE, amp: float = 1.0) -> np.ndarray:
    """Warm Rhodes-like electric piano tone (fundamental + soft bell harmonics)."""
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Fast attack, smooth exponential decay + release tail.
    attack = np.minimum(1.0, t / 0.008)
    decay = np.exp(-t * 3.2)
    # Soft bell transient on 2nd/3rd/4th harmonics.
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 2.2)
        + 0.35 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 5.0)
        + 0.18 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 8.5)
        + 0.08 * np.sin(2 * np.pi * 4 * freq * t) * np.exp(-t * 14.0)
    )
    # Subtle tremolo for stereo width.
    env = attack * (0.35 + 0.65 * decay)
    release_n = min(n, int(0.03 * sr))
    if release_n > 0:
        env[-release_n:] *= np.linspace(1.0, 0.0, release_n)
    return (amp * sig * env).astype(np.float32)


def make_chord_groove(out_path: Path, target_dbfs: float = -24.0) -> None:
    bpm = 120.0
    beat_sec = 60.0 / bpm  # 0.5 s
    num_bars = 8
    total_sec = num_bars * 4 * beat_sec  # 16.0 s = 400 frames
    total_samples = int(round(total_sec * SAMPLE_RATE))
    # Snap cleanly to FRAME_SAMPLES.
    total_samples = (total_samples // FRAME_SAMPLES) * FRAME_SAMPLES

    left = np.zeros(total_samples, dtype=np.float64)
    right = np.zeros(total_samples, dtype=np.float64)

    # Clear 4-bar progression repeated twice: Am7 -> Fmaj7 -> Cmaj7 -> G7
    chords = [
        [57, 60, 64, 67],  # Am7 (A3, C4, E4, G4)
        [53, 57, 60, 64],  # Fmaj7 (F3, A3, C4, E4)
        [48, 55, 60, 64],  # C (C3, G3, C4, E4)
        [55, 59, 62, 65],  # G7 (G3, B3, D4, F4)
    ]
    # Rhythmic pattern within each bar (beat offsets in beats, duration in beats, velocity)
    # Strong downbeat + syncopated comping so tempo & meter are unmistakable.
    hits = [
        (0.0, 0.9, 1.00),
        (1.0, 0.45, 0.65),
        (1.5, 0.75, 0.85),
        (2.5, 0.45, 0.60),
        (3.0, 0.85, 0.80),
    ]
    # Simple melody arpeggio notes on top (MIDI pitches per chord)
    melody = [
        [(0.0, 72), (1.0, 76), (2.0, 79), (3.0, 76)],  # Am
        [(0.0, 72), (1.0, 77), (2.0, 76), (3.0, 72)],  # F
        [(0.0, 76), (1.0, 79), (2.0, 76), (3.0, 72)],  # C
        [(0.0, 74), (1.0, 77), (2.0, 74), (3.0, 71)],  # G
    ]

    for bar in range(num_bars):
        chord = chords[bar % len(chords)]
        mel = melody[bar % len(melody)]
        bar_start = bar * 4.0 * beat_sec

        for beat_off, dur_beats, vel in hits:
            start_s = bar_start + beat_off * beat_sec
            for i, note in enumerate(chord):
                # Slight strum delay (8 ms per voice) for natural feel.
                idx = int(round((start_s + i * 0.008) * SAMPLE_RATE))
                tone = synth_ep_note(midi_to_hz(note), dur_beats * beat_sec, amp=vel * 0.25)
                end = min(total_samples, idx + len(tone))
                if end > idx:
                    pan = 0.35 + 0.3 * (i / max(1, len(chord) - 1))
                    left[idx:end] += tone[: end - idx] * (1.0 - pan * 0.4)
                    right[idx:end] += tone[: end - idx] * (0.6 + pan * 0.4)

        for beat_off, note in mel:
            idx = int(round((bar_start + beat_off * beat_sec) * SAMPLE_RATE))
            tone = synth_ep_note(midi_to_hz(note), 0.75 * beat_sec, amp=0.35)
            end = min(total_samples, idx + len(tone))
            if end > idx:
                left[idx:end] += tone[: end - idx] * 0.85
                right[idx:end] += tone[: end - idx] * 1.0

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    cur_db = rms_dbfs(stereo)
    gain = 10.0 ** ((target_dbfs - cur_db) / 20.0)
    stereo = np.clip(stereo * gain, -0.95, 0.95).astype(np.float32)

    write_wav(out_path, stereo, SAMPLE_RATE)
    print(
        f"Wrote {out_path}: {stereo.shape[0] / SAMPLE_RATE:.2f}s "
        f"({stereo.shape[0] // FRAME_SAMPLES} frames), RMS={rms_dbfs(stereo):.1f} dBFS"
    )


if __name__ == "__main__":
    out = ROOT / "test_audio" / "ep_chords_120bpm_Am.wav"
    make_chord_groove(out)
