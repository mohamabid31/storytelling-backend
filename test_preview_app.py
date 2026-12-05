import os
import unittest
from unittest.mock import patch

import httpx
from preview_app import app, calls


class PreviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        calls.clear()
        self.env = patch.dict(os.environ, {"PREVIEW_ACCESS_CODE": "test-access"})
        self.env.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://preview")

    async def asyncTearDown(self):
        await self.client.aclose()
        self.env.stop()

    async def test_unauthorized_requests_cannot_generate_audio(self):
        with patch("preview_app.fish.synthesize") as synth:
            response = await self.client.post("/api/preview", json={"text": "Hello"})
            self.assertEqual(response.status_code, 401)
            synth.assert_not_called()

    async def test_authorized_audio_identifies_fallback(self):
        with patch("preview_app.fish.synthesize", return_value=(b"ID3sample", "polly")):
            response = await self.client.post("/api/preview", json={"text": "Hello"}, headers={"X-Preview-Access": "test-access"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"ID3sample")
        self.assertEqual(response.headers["X-Story-TTS-Provider"], "polly")
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    async def test_preview_rejects_arbitrary_provider_and_limits_requests(self):
        headers = {"X-Preview-Access": "test-access"}
        response = await self.client.post("/api/preview", json={"text": "Hello", "voice": "paid-model"}, headers=headers)
        self.assertEqual(response.status_code, 400)
        with patch("preview_app.fish.synthesize", return_value=(b"ID3sample", "fish")):
            for _ in range(8):
                self.assertEqual((await self.client.post("/api/preview", json={"text": "Hello"}, headers=headers)).status_code, 200)
            self.assertEqual((await self.client.post("/api/preview", json={"text": "Hello"}, headers=headers)).status_code, 429)

    async def test_preview_page_has_no_provider_secret(self):
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("test-access", response.text)
        self.assertNotIn("FISH_API_KEY", response.text)
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])


if __name__ == "__main__":
    unittest.main()
