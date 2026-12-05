import concurrent.futures
import ast
import io
import json
import logging
from pathlib import Path
import re
import unittest
from unittest.mock import Mock, patch

from story_speech import SpeechConfig, StorySpeech, narration_text
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse, JSONResponse


class AudioResponse:
    status = 200
    headers = {"Content-Type": "audio/mpeg"}

    def __init__(self, audio=b"ID3test-audio"):
        self.audio = audio

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, size):
        return self.audio[:size]


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.polly = Mock()
        self.polly.synthesize_speech.side_effect = lambda **kw: {"AudioStream": io.BytesIO(b"joanna")}
        self.open = Mock(return_value=AudioResponse())
        self.config = SpeechConfig(provider="fish", api_key="test-secret")
        self.speech = StorySpeech(self.polly, self.config, self.open)

    def test_default_never_calls_fish(self):
        with patch.dict("os.environ", {}, clear=True):
            speech = StorySpeech(self.polly, opener=self.open)
        self.assertEqual(speech.synthesize("Hello"), (b"joanna", "polly"))
        self.open.assert_not_called()

    def test_request_uses_selected_voice_free_model_and_binary_audio(self):
        self.assertEqual(self.speech.synthesize("Hello"), (b"ID3test-audio", "fish"))
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.fish.audio/v1/tts")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        self.assertEqual(request.get_header("Model"), "s3-pro-free")
        body = json.loads(request.data)
        self.assertEqual(body["reference_id"], "5e34045cc3314c7383e774a6b64367a8")
        self.assertEqual(body["format"], "mp3")
        self.polly.synthesize_speech.assert_not_called()
        self.assertNotIn("test-secret", repr(self.config))

    def test_delivery_cues_preserve_all_story_words(self):
        text = 'Amira stopped. "Oliver, look," she whispered. "Catch it!" she cried. Then it sang.'
        directed = narration_text(text)
        spoken = re.sub(r"\[[^]]*\]", "", directed)
        self.assertEqual(" ".join(spoken.split()), text)
        self.assertIn("[whispering gently", directed)
        self.assertIn("[excited character dialogue", directed)

    def test_curly_quotes_and_literal_brackets_remain_spoken(self):
        directed = narration_text('“Hello,” she said. A sign read [welcome].')
        self.assertIn('“Hello,”', directed)
        self.assertIn('(welcome)', directed)

    def test_missing_key_uses_joanna(self):
        self.speech.config = SpeechConfig(provider="fish")
        self.assertEqual(self.speech.synthesize("Hello"), (b"joanna", "polly"))
        self.open.assert_not_called()

    def test_timeout_falls_back_once_with_original_text(self):
        self.open.side_effect = TimeoutError("Do not log this sensitive body")
        with self.assertLogs("story_speech", level="WARNING") as logs:
            self.assertEqual(self.speech.synthesize("A complete story."), (b"joanna", "polly"))
        self.open.assert_called_once()
        self.assertNotIn("sensitive body", " ".join(logs.output))
        self.assertEqual(self.polly.synthesize_speech.call_args.kwargs["Text"], "A complete story.")

    def test_json_or_corrupt_audio_falls_back(self):
        for response in (AudioResponse(b'{"error":"failed"}'), AudioResponse(b"")):
            self.open.return_value = response
            self.assertEqual(self.speech.synthesize("Hello"), (b"joanna", "polly"))
        response = AudioResponse()
        response.headers = {"Content-Type": "application/json"}
        self.open.return_value = response
        self.assertEqual(self.speech.synthesize("Hello"), (b"joanna", "polly"))

    def test_replay_and_concurrent_replay_use_one_generation(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(self.speech.synthesize, ["Same story"] * 5))
        self.assertEqual(len(results), 5)
        self.open.assert_called_once()

    def test_expiry_generates_again(self):
        clock = Mock(return_value=0)
        self.speech.clock = clock
        self.speech.synthesize("Hello")
        clock.return_value = 1801
        self.speech.synthesize("Hello")
        self.assertEqual(self.open.call_count, 2)

    def test_cache_is_bounded(self):
        for n in range(40):
            self.speech.synthesize(str(n))
        self.assertEqual(len(self.speech.cache), 32)
        self.assertEqual(self.speech.cache_bytes, 32 * len(b"ID3test-audio"))

    def test_empty_input_does_not_call_providers(self):
        with self.assertRaises(ValueError):
            self.speech.synthesize("  ")
        self.open.assert_not_called()
        self.polly.synthesize_speech.assert_not_called()

    def test_long_story_fallback_preserves_every_character(self):
        self.open.side_effect = TimeoutError()
        text = "A complete story. " * 500
        self.speech.synthesize(text)
        calls = self.polly.synthesize_speech.call_args_list
        self.assertEqual("".join(c.kwargs["Text"] for c in calls), text.strip())
        self.assertTrue(all(len(c.kwargs["Text"]) <= 3000 for c in calls))


class EndpointTests(unittest.IsolatedAsyncioTestCase):
    def load_handler(self, speech):
        tree = ast.parse(Path("main.py").read_text())
        handler = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "text_to_speech")
        handler.decorator_list = []
        handler.args.args[0].annotation = None
        namespace = {"story_speech": speech, "run_in_threadpool": run_in_threadpool,
                     "StreamingResponse": StreamingResponse, "JSONResponse": JSONResponse,
                     "logger": logging.getLogger("test-endpoint")}
        exec(compile(ast.Module(body=[handler], type_ignores=[]), "main.py", "exec"), namespace)
        return namespace["text_to_speech"]

    async def test_existing_contract_streams_audio_and_reports_actual_provider(self):
        speech = Mock()
        speech.synthesize.return_value = (b"ID3audio", "fish")
        response = await self.load_handler(speech)(type("Request", (), {"text": "A story"})())
        self.assertEqual(response.media_type, "audio/mpeg")
        self.assertEqual(response.headers["X-Story-TTS-Provider"], "fish")
        self.assertEqual(b"".join([chunk async for chunk in response.body_iterator]), b"ID3audio")

    async def test_provider_errors_do_not_expose_credentials_or_story(self):
        speech = Mock()
        speech.synthesize.side_effect = ValueError("secret-token-and-private-story")
        response = await self.load_handler(speech)(type("Request", (), {"text": "A story"})())
        self.assertEqual(response.status_code, 500)
        self.assertNotIn(b"secret-token", response.body)


if __name__ == "__main__":
    unittest.main()
