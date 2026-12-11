# Magenta RT 3 Live for Linux (JAX CUDA + PipeWire)

Real-time **Audio-to-Audio (A2A)** musical accompaniment with Google's [Magenta RealTime 3 (`mrt3_base`)](https://github.com/magenta/magenta-realtime) on **Linux** (tested on Omarchy / Arch Linux with NVIDIA CUDA + PipeWire).

![Magenta RT 3 Live Studio Dashboard on Linux](docs/studio-dashboard.jpg)
*3-column Studio Web UI with embedded live webcam (`getUserMedia`), real-time PipeWire audio meters, 44 built-in presets, Listen-First count-in, and live guidance/temperature controls (captured live on Omarchy Linux + RTX 4090).*

Upstream `magenta-realtime` ships its live jamming loop and streaming SpectroStream encoder only for Apple Silicon (MLX) and marks Linux as offline-only. This repo brings the live jamming path to Linux GPUs with:

- **Streaming JAX/CUDA SpectroStream encoder** (`magenta_live/encoder.py`) — causal streaming convolutions + RVQ encoding (48 kHz stereo → 8 tokens per 40 ms frame) running natively on CUDA.
- **Live JAX/CUDA A2A engine** (`magenta_live/engine.py`) — single-step streaming inference at ~26–28 ms/step on an RTX 4090 (real-time budget: 40 ms/step = 25 steps/s).
- **PipeWire / PipeWire-JACK audio engine** (`magenta_live/live.py`) — live duplex audio I/O, **Listen First** silent tempo/key count-in, **Drop Out** (`Spacebar`), live **Pocket Offset** delay line, and **MusicCoCa** live input style mirroring (`magenta_live/live_style.py`).
- **Studio Broadcast Web UI** (`magenta_live/server.py`, `magenta_live/web/index.html`) — local localhost UI (`127.0.0.1:8765`) with real-time meters, 44 built-in presets, live sliders (role, prompt, coherence, guidance, temperature, top-k), multi-stem WAV recording (`input`, `accomp`, and beat-aligned `mix`), and an optional embedded webcam card.

---

## Requirements

- **OS:** Linux with PipeWire (tested on Omarchy / Arch Linux; works on any modern PipeWire distro)
- **GPU:** NVIDIA CUDA GPU with **>= 16 GB VRAM** recommended (`mrt3_base` + JAX compilation uses ~18.5 GB on a 24 GB card; must run < 40 ms per 40 ms audio frame for real-time audio)
- **Python:** 3.12+
- **Audio:** **Headphones strongly recommended** (wired headphones or a wired USB audio interface give the lowest latency and prevent speaker bleed back into your mic)
- **System audio libraries:** PortAudio plus PipeWire's ALSA/JACK bridges (`pacman -S portaudio pipewire-alsa pipewire-jack` on Arch/Omarchy, or `sudo apt install libportaudio2 pipewire-alsa pipewire-jack` on Ubuntu/Debian)

---

## Quickstart

### 1. Clone and create a Python 3.12 virtual environment
```bash
git clone https://github.com/pbarnhill2/magenta-live-linux.git
cd magenta-live-linux
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install `magenta-rt` (JAX CUDA backend) and this package
```bash
pip install --upgrade pip
pip install "jax[cuda13]"
pip install "magenta-rt[jax] @ git+https://github.com/magenta/magenta-realtime.git@2adbefa"
pip install -e .
```
*(Pinned to tested upstream commit `2adbefa`. If your driver uses CUDA 12 instead of CUDA 13, install `"jax[cuda12]"` instead.)*

### 3. Download the official Magenta RT 3 (`--a2a`) weights
Model checkpoints (~11 GB total) are fetched directly from Google via the official `mrt` CLI into `~/Documents/Magenta/magenta-rt-v3` (override with `MAGENTA_HOME=/your/path`). Be sure to include `--a2a` so the v3 Audio-to-Audio repository is selected:
```bash
mrt models init --a2a
mrt checkpoints download mrt3_base --a2a
```

### 4. Launch the live web UI
```bash
python scripts/web_app.py
```
This starts a **localhost-only** server at `http://127.0.0.1:8765` and opens it in your browser. Initial GPU kernel compilation takes ~20–30 seconds on startup.

You can also jam directly from the terminal without the browser UI:
```bash
python scripts/live_jam.py --list-devices
python scripts/live_jam.py \
  --prompt "warm upright bass and brushed acoustic drum kit" \
  --role bass+drums \
  --input-gain-db 6
```

Or run offline file-to-file accompaniment on any WAV file:
```bash
python scripts/file_to_file.py input.wav -o outputs/accomp.wav \
  --prompt "warm upright bass and tight drum kit" \
  --role bass+drums \
  --mix-out outputs/mix_blend.wav
```

---

## Low-Latency Linux Audio Tips

Magenta RT 3 processes audio in **40 ms frames** and is trained with **~6 frames (240 ms)** of beat anticipation so the backing band can land on the downbeat of a steady groove.

1. **Use PipeWire System Default (single duplex stream)** when your mic and headphones are separate USB devices, and set PipeWire's quantum to `512` (10.7 ms) for zero-xrun stability while jamming:
   ```bash
   pw-metadata -n settings 0 clock.force-quantum 512
   # Reset back to default when finished:
   pw-metadata -n settings 0 clock.force-quantum 0
   ```
2. **Use wired headphones or a wired USB audio interface** (e.g., Focusrite Scarlett, Audient EVO, UA Volt) — wireless headsets add ~20–30 ms of RF latency, and open speakers bleed back into your mic and confuse chord tracking.
3. **Tune `Pocket Offset` by ear:** Lower values make the band hit earlier; higher values shift it later to match your specific hardware round-trip.
4. **Watch the input meter:** Aim for peaks around `-18` to `-6 dBFS` without clipping `0 dBFS`.

---

## Security & Privacy Notes

- The web UI enforces **loopback-only binding** (`127.0.0.1`, `localhost`, or `::1`).
- Every HTTP and WebSocket request validates the `Host` header (blocking DNS rebinding), and `/ws` requires an exact matching loopback `Origin` including port (blocking cross-site WebSocket hijacking).
- All WebSocket parameter updates are strictly type-checked, finite-checked, and range-validated before reaching audio/model state.
- Recording playback serves only `.wav` files strictly inside `outputs/recordings/` (path traversal blocked) and renders filenames via DOM `textContent` (no HTML injection).
- The optional **Studio Camera** card uses standard browser `getUserMedia` locally and never streams video off your machine.

---

## Running Tests (No GPU Required)

```bash
python -m unittest discover -s tests -v
```

---

## Credits & License

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
Built on top of Google LLC's [magenta-realtime](https://github.com/magenta/magenta-realtime).
