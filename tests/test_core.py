"""Core unit, audio, and security tests for magenta-live-linux (no GPU required)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp.test_utils import AioHTTPTestCase
from scipy.io import wavfile

from magenta_live.audio_io import FRAME_SAMPLES, SAMPLE_RATE, load_audio
from magenta_live.live import StereoDelayLine, StereoFifo, validate_params_update
from magenta_live.server import MagentaWebApp, load_presets


class TestAudioAndValidation(unittest.TestCase):
    def test_stereo_fifo_copies_reused_callback_buffer(self) -> None:
        """Regression test: StereoFifo.push must copy stereo float32 buffers so PortAudio reuse cannot alias."""
        fifo = StereoFifo(max_samples=FRAME_SAMPLES * 4)
        reused_buf = np.full((512, 2), 0.25, dtype=np.float32)
        fifo.push(reused_buf)

        # Simulate PortAudio overwriting the C callback buffer immediately on the next tick.
        reused_buf[:] = -0.75
        fifo.push(reused_buf)

        out = fifo.pop_exact(1024, timeout=0.1)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertTrue(np.allclose(out[:512], 0.25))
        self.assertTrue(np.allclose(out[512:], -0.75))

    def test_stereo_fifo_respects_max_samples_cap(self) -> None:
        fifo = StereoFifo(max_samples=1000)
        fifo.push(np.ones((600, 2), dtype=np.float32))
        dropped = fifo.push(np.ones((600, 2), dtype=np.float32) * 2.0)
        self.assertEqual(dropped, 200)
        self.assertEqual(fifo.available, 1000)

    def test_stereo_delay_line_zero_and_offset(self) -> None:
        dl = StereoDelayLine(max_frames=8)
        block = np.ones((FRAME_SAMPLES, 2), dtype=np.float32) * 0.5
        out0 = dl.process(block, delay_frames=0.0)
        self.assertTrue(np.allclose(out0, 0.5))

        dl.reset()
        out1 = dl.process(block, delay_frames=1.0)
        self.assertTrue(np.allclose(out1, 0.0))
        out2 = dl.process(np.zeros_like(block), delay_frames=1.0)
        self.assertTrue(np.allclose(out2, 0.5))

    def test_load_audio_uint8_pcm_silence_is_zero(self) -> None:
        """8-bit unsigned PCM midpoint (128) must map to 0.0, not +0.502."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "u8.wav"
            wavfile.write(str(p), SAMPLE_RATE, np.full((FRAME_SAMPLES * 2,), 128, dtype=np.uint8))
            loaded = load_audio(p)
            self.assertEqual(loaded.shape, (FRAME_SAMPLES * 2, 2))
            self.assertTrue(np.allclose(loaded, 0.0, atol=1e-6))

    def test_validate_params_update_rejects_bad_and_nan(self) -> None:
        valid = validate_params_update({"input_gain_db": 6, "top_k": 20, "role": "drums+bass", "drop_out": False})
        self.assertEqual(valid["role"], "bass+drums")
        self.assertEqual(valid["input_gain_db"], 6.0)

        for bad in [
            {"input_gain_db": "bad"},
            {"input_gain_db": float("nan")},
            {"input_gain_db": float("inf")},
            {"input_gain_db": 999.0},
            {"top_k": 12.5},
            {"top_k": True},
            {"role": "kazoo"},
            {"prompt": "x" * 600},
            {"unknown_field": 1},
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_params_update(bad)

    def test_bundled_presets_load(self) -> None:
        presets = load_presets()
        self.assertGreaterEqual(len(presets), 40)
        first = presets[0]
        self.assertIn("id", first)
        self.assertIn("title", first)
        self.assertEqual(len(first["tokens"]), 12)


class TestWebServerSecurity(AioHTTPTestCase):
    async def get_application(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._rec_patch = patch("magenta_live.server.RECORDINGS_DIR", Path(self._tmpdir.name))
        self._rec_patch.start()
        self.webapp = MagentaWebApp(load_model=False)
        return self.webapp.create_app()

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._rec_patch.stop()
        self._tmpdir.cleanup()

    async def test_index_and_state(self):
        resp = await self.client.get("/")
        self.assertEqual(resp.status, 200)
        html = await resp.text()
        self.assertIn("MAGENTA RT 3", html)

        st = await self.client.get("/api/state")
        self.assertEqual(st.status, 200)
        data = await st.json()
        self.assertEqual(data["model_status"], "mock")
        self.assertGreaterEqual(len(data["presets"]), 40)

    async def test_host_header_blocks_dns_rebinding(self):
        resp = await self.client.get("/api/state", headers={"Host": "evil.example.com:8765"})
        self.assertEqual(resp.status, 403)

    async def test_recordings_blocks_traversal_and_non_wav(self):
        secret = Path(self._tmpdir.name) / "secret.txt"
        secret.write_text("nope", encoding="utf-8")

        r1 = await self.client.get("/recordings/secret.txt")
        self.assertEqual(r1.status, 400)

        r2 = await self.client.get("/recordings/..%2F..%2Fetc%2Fpasswd")
        self.assertIn(r2.status, (400, 404))

        valid = Path(self._tmpdir.name) / "ok.wav"
        valid.write_bytes(b"RIFF")
        r3 = await self.client.get("/recordings/ok.wav")
        self.assertEqual(r3.status, 200)

    async def test_websocket_rejects_foreign_and_wrong_port_origin(self):
        ws_headers = {
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
            "Sec-WebSocket-Version": "13",
        }
        r1 = await self.client.get("/ws", headers={**ws_headers, "Origin": "https://evil.example.com"})
        self.assertEqual(r1.status, 403)

        # Cross-localhost-port CSWSH attempt must also be rejected.
        wrong_port = self.server.port + 1
        r2 = await self.client.get("/ws", headers={**ws_headers, "Origin": f"http://127.0.0.1:{wrong_port}"})
        self.assertEqual(r2.status, 403)

    async def test_websocket_rejects_malformed_params(self):
        async with self.client.ws_connect("/ws") as ws:
            init_msg = await ws.receive_json()
            self.assertEqual(init_msg["type"], "state")

            await ws.send_json({"type": "set_params", "params": {"input_gain_db": "bad"}})
            err = await ws.receive_json()
            self.assertEqual(err["type"], "error")


if __name__ == "__main__":
    unittest.main()
