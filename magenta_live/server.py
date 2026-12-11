"""Local HTTP + WebSocket server for the Magenta RealTime 3 Linux live UI."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from aiohttp import web

from .live import (
    LiveJamSession,
    LiveMetrics,
    LiveParams,
    list_audio_devices,
    validate_params_update,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = Path(__file__).resolve().parent
WEB_DIR = PKG_DIR / "web"
BUNDLED_PRESETS_PATH = PKG_DIR / "data" / "presets.json"
UPSTREAM_PRESETS_PATH = (
    ROOT / "magenta-realtime" / "examples" / "hello_a2a" / "presets" / "presets.json"
)
RECORDINGS_DIR = Path(
    os.environ.get("MAGENTA_LIVE_RECORDINGS_DIR", str(ROOT / "outputs" / "recordings"))
)
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _parse_host_header(raw_host: str) -> tuple[str, int | None] | None:
    if not raw_host:
        return None
    parsed = urlparse(f"http://{raw_host}")
    if not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname.lower(), port


def _is_allowed_host(request: web.Request, bind_port: int | None) -> bool:
    """Validate Host header strictly against loopback authorities to prevent DNS rebinding."""
    parsed = _parse_host_header(request.host or "")
    if parsed is None:
        return False
    host, port = parsed
    if host not in LOOPBACK_HOSTS:
        return False
    if bind_port is not None and port != bind_port:
        return False
    return True


def _is_allowed_ws_origin(request: web.Request, bind_port: int | None) -> bool:
    """Require an exact loopback Origin (including port) on browser WebSocket connections."""
    if not _is_allowed_host(request, bind_port):
        return False
    origin = request.headers.get("Origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        return False
    try:
        origin_port = parsed.port
    except ValueError:
        return False
    expected_port = bind_port if bind_port is not None else request.url.port
    if expected_port is not None and origin_port != expected_port:
        return False
    return True


def load_presets() -> list[dict[str, Any]]:
    """Load built-in hello_a2a presets (title, id, 12-level tokens, suggested roles)."""
    presets_path = BUNDLED_PRESETS_PATH if BUNDLED_PRESETS_PATH.exists() else UPSTREAM_PRESETS_PATH
    if not presets_path.exists():
        logger.warning("Presets file not found at %s", presets_path)
        return []
    try:
        raw = json.loads(presets_path.read_text(encoding="utf-8"))
        presets: list[dict[str, Any]] = []
        for group in raw:
            for item in group.get("presets", []):
                presets.append(
                    {
                        "id": str(item["id"]),
                        "title": str(item["title"]),
                        "tokens": [int(t) for t in item.get("tokens", [])],
                        "roles": list(item.get("roles", [])),
                    }
                )
        return presets
    except Exception:
        logger.exception("Failed to parse presets.json")
        return []


def list_recordings() -> list[dict[str, Any]]:
    """Return recent saved recording sets in outputs/recordings/."""
    if not RECORDINGS_DIR.exists():
        return []
    wavs = sorted(
        RECORDINGS_DIR.glob("*.wav"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for p in wavs[:30]:
        st = p.stat()
        items.append(
            {
                "name": p.name,
                "url": f"/recordings/{quote(p.name, safe='')}",
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )
    return items


class MagentaWebApp:
    """Bridges the aiohttp WebSocket/HTTP server and `LiveJamSession`."""

    def __init__(self, load_model: bool = True, bind_port: int | None = None) -> None:
        self._load_model = load_model
        self._bind_port = bind_port
        self.presets = load_presets()
        self._presets_by_id = {p["id"]: p for p in self.presets}

        self.model_status: str = "loading" if load_model else "mock"
        self.model_error: str | None = None
        self.load_time_sec: float | None = None

        self.session: LiveJamSession | None = None
        self._fallback_params = LiveParams()
        self.input_device: str = "pipewire"
        self.output_device: str = "pipewire"

        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[web.WebSocketResponse] = set()
        self._op_lock = threading.Lock()

        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

    def _serialize_devices(self) -> dict[str, list[dict[str, Any]]]:
        devs = list_audio_devices()
        return {
            "inputs": [dataclasses.asdict(d) for d in devs["inputs"]],
            "outputs": [dataclasses.asdict(d) for d in devs["outputs"]],
        }

    def _current_params_dict(self) -> dict[str, Any]:
        if self.session is not None:
            return dataclasses.asdict(self.session.get_params())
        return dataclasses.asdict(self._fallback_params)

    def build_state_payload(self) -> dict[str, Any]:
        running = self.session.is_running if self.session is not None else False
        recording = self.session.is_recording if self.session is not None else False
        last_m = (
            dataclasses.asdict(self.session.last_metrics)
            if (self.session is not None and self.session.last_metrics is not None and running)
            else None
        )
        return {
            "type": "state",
            "model_status": self.model_status,
            "model_error": self.model_error,
            "load_time_sec": self.load_time_sec,
            "running": running,
            "recording": recording,
            "input_device": self.input_device,
            "output_device": self.output_device,
            "params": self._current_params_dict(),
            "devices": self._serialize_devices(),
            "presets": [
                {"id": p["id"], "title": p["title"], "roles": p["roles"]}
                for p in self.presets
            ],
            "recordings": list_recordings(),
            "metrics": last_m,
        }

    async def _broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        msg = json.dumps(payload)
        dead: list[web.WebSocketResponse] = []
        for ws in list(self._clients):
            try:
                await ws.send_str(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def _broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if self._loop is not None and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._broadcast(payload), self._loop)

    def _on_metrics(self, m: LiveMetrics) -> None:
        self._broadcast_threadsafe({"type": "metrics", "data": dataclasses.asdict(m)})

    def _load_model_worker(self) -> None:
        t0 = time.perf_counter()
        try:
            logger.info("Background loading MRT3 + streaming SpectroStream encoder...")
            with self._op_lock:
                init_params = dataclasses.replace(self._fallback_params)
                init_in = self.input_device
                init_out = self.output_device
            init_tokens = None
            if init_params.preset_id and init_params.preset_id in self._presets_by_id:
                init_tokens = self._presets_by_id[init_params.preset_id]["tokens"]
            session = LiveJamSession(
                params=init_params,
                initial_preset_tokens=init_tokens,
                input_device=init_in,
                output_device=init_out,
                on_metrics=self._on_metrics,
                metrics_interval_sec=0.1,  # 10 Hz meters for smooth browser UI
            )
            session.warmup(frames=10)
            with self._op_lock:
                latest = dataclasses.replace(self._fallback_params)
                latest_tokens = (
                    self._presets_by_id[latest.preset_id]["tokens"]
                    if latest.preset_id and latest.preset_id in self._presets_by_id
                    else None
                )
                session.update_params(preset_tokens=latest_tokens, **dataclasses.asdict(latest))
                session.set_devices(self.input_device, self.output_device)
                self.session = session
                self.load_time_sec = round(time.perf_counter() - t0, 1)
                self.model_status = "ready"
            logger.info("MRT3 ready in %.1fs!", self.load_time_sec)
        except Exception as e:
            logger.exception("Failed to initialize MRT3 live engine")
            self.model_status = "error"
            self.model_error = str(e)
        self._broadcast_threadsafe(self.build_state_payload())

    async def on_startup(self, app: web.Application) -> None:
        del app
        self._loop = asyncio.get_running_loop()
        if self._load_model:
            t = threading.Thread(
                target=self._load_model_worker, name="mrt3-loader", daemon=True
            )
            t.start()

    async def on_cleanup(self, app: web.Application) -> None:
        del app
        for ws in list(self._clients):
            await ws.close()
        self._clients.clear()
        with self._op_lock:
            if self.session is not None:
                if self.session.is_recording:
                    try:
                        self._save_recording_locked()
                    except Exception:
                        logger.exception("Failed to save active recording on shutdown")
                self.session.stop()

    async def handle_index(self, request: web.Request) -> web.StreamResponse:
        del request
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_state(self, request: web.Request) -> web.Response:
        del request
        return web.json_response(self.build_state_payload())

    async def handle_devices(self, request: web.Request) -> web.Response:
        del request
        return web.json_response(self._serialize_devices())

    async def handle_recording_file(self, request: web.Request) -> web.StreamResponse:
        filename = request.match_info["filename"]
        # Prevent path traversal and only serve WAV recordings.
        if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".wav"):
            raise web.HTTPBadRequest(text="Invalid filename")
        rec_root = RECORDINGS_DIR.resolve()
        path = (rec_root / filename).resolve()
        if path.parent != rec_root or not path.is_file():
            raise web.HTTPNotFound(text="Recording not found")
        return web.FileResponse(path)

    def _apply_command_sync(self, cmd: dict[str, Any]) -> dict[str, Any]:
        ctype = cmd.get("type")
        with self._op_lock:
            if ctype == "refresh_devices":
                return self.build_state_payload()

            if ctype == "set_devices":
                if "input_device" in cmd:
                    self.input_device = str(cmd["input_device"])
                if "output_device" in cmd:
                    self.output_device = str(cmd["output_device"])
                if self.session is not None:
                    was_running = self.session.is_running
                    if was_running:
                        self.session.stop()
                    self.session.set_devices(self.input_device, self.output_device)
                    if was_running:
                        self.session.start()
                return self.build_state_payload()

            if ctype == "start":
                if "input_device" in cmd:
                    self.input_device = str(cmd["input_device"])
                if "output_device" in cmd:
                    self.output_device = str(cmd["output_device"])
                if self.session is None:
                    return {"type": "error", "message": f"Model not ready ({self.model_status})"}
                self.session.set_devices(self.input_device, self.output_device)
                self.session.start()
                return self.build_state_payload()

            if ctype == "stop":
                if self.session is not None:
                    if self.session.is_recording:
                        self._save_recording_locked()
                    self.session.stop()
                return self.build_state_payload()

            if ctype == "reset":
                if self.session is not None:
                    self.session.reset_stream()
                return self.build_state_payload()

            if ctype == "set_params":
                raw = cmd.get("params")
                if not isinstance(raw, dict):
                    return {"type": "error", "message": "params must be an object"}
                try:
                    clean = validate_params_update(raw)
                except ValueError as exc:
                    return {"type": "error", "message": str(exc)}
                if self.session is not None:
                    self.session.update_params(**clean)
                else:
                    for k, v in clean.items():
                        setattr(self._fallback_params, k, v)
                return self.build_state_payload()

            if ctype == "select_preset":
                pid = str(cmd.get("preset_id", ""))
                preset = self._presets_by_id.get(pid)
                if preset is None:
                    return {"type": "error", "message": f"Unknown preset: {pid}"}
                updates: dict[str, Any] = {
                    "prompt": preset["title"],
                    "preset_id": preset["id"],
                }
                if cmd.get("apply_role", True) and preset.get("roles"):
                    roles = sorted(preset["roles"], key=lambda r: ("bass", "drums", "other").index(r))
                    updates["role"] = "+".join(roles)
                if self.session is not None:
                    self.session.update_params(preset_tokens=preset["tokens"], **updates)
                else:
                    for k, v in updates.items():
                        setattr(self._fallback_params, k, v)
                return self.build_state_payload()

            if ctype == "start_recording":
                if self.session is None or not self.session.is_running:
                    return {"type": "error", "message": "Start live jamming before recording."}
                self.session.start_recording()
                return self.build_state_payload()

            if ctype == "stop_recording":
                if self.session is not None and self.session.is_recording:
                    self._save_recording_locked()
                return self.build_state_payload()

            return {"type": "error", "message": f"Unknown command: {ctype!r}"}

    def _save_recording_locked(self) -> dict[str, Any]:
        assert self.session is not None
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = RECORDINGS_DIR / f"jam_{ts}_accomp.wav"
        in_path = RECORDINGS_DIR / f"jam_{ts}_input.wav"
        mix_path = RECORDINGS_DIR / f"jam_{ts}_mix.wav"
        return self.session.stop_recording(
            output_path=out_path, input_path=in_path, mix_path=mix_path
        )

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        if not _is_allowed_ws_origin(request, self._bind_port):
            raise web.HTTPForbidden(text="Cross-origin WebSocket rejected")
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=64 * 1024)
        await ws.prepare(request)
        self._clients.add(ws)
        try:
            await ws.send_str(json.dumps(self.build_state_payload()))
            async for msg in ws:
                if msg.type != web.WSMsgType.TEXT:
                    continue
                try:
                    cmd = json.loads(msg.data)
                    if not isinstance(cmd, dict):
                        await ws.send_str(json.dumps({"type": "error", "message": "Invalid command payload"}))
                        continue
                    loop = asyncio.get_running_loop()
                    resp = await loop.run_in_executor(
                        None, self._apply_command_sync, cmd
                    )
                    if resp.get("type") == "error":
                        await ws.send_str(json.dumps(resp))
                    else:
                        await self._broadcast(resp)
                except Exception as e:
                    logger.exception("WebSocket command failed")
                    await ws.send_str(
                        json.dumps({"type": "error", "message": str(e)})
                    )
        finally:
            self._clients.discard(ws)
        return ws

    def create_app(self) -> web.Application:
        @web.middleware
        async def host_guard_middleware(request: web.Request, handler):
            if not _is_allowed_host(request, self._bind_port):
                raise web.HTTPForbidden(text="Invalid Host header")
            return await handler(request)

        app = web.Application(middlewares=[host_guard_middleware])
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/api/state", self.handle_state)
        app.router.add_get("/api/devices", self.handle_devices)
        app.router.add_get("/recordings/{filename}", self.handle_recording_file)
        app.router.add_get("/ws", self.handle_ws)
        return app
