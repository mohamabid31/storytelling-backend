# British story narration trial

Status: isolated proposal; do not merge or deploy production until voice approval.

The existing `POST /tts` contract still accepts `{ "text": "..." }` and returns
`audio/mpeg`. Consumers do not choose providers, models, credentials or voice IDs.
This covers all clients that use this backend route. No frontend deployment,
story generation, subscription allowance or phonics changes are required.

## Preview configuration only

Set these server-side variables on a separate preview service:

```
STORY_TTS_PROVIDER=fish
FISH_TTS_MODEL=s3-pro-free
FISH_VOICE_ID=5e34045cc3314c7383e774a6b64367a8
FISH_API_KEY=<secret supplied through hosting secret settings>
```

Never commit a key or put one in a frontend variable. Existing services default
to Polly. `s3-pro-free` is for testing, not production. Account registration and
Studio credits are separate from API access; the developer API needs its own key.
Do not upgrade a subscription or purchase credits to run this trial.

Before exposing a preview, protect it with hosting authentication and use an
exact allowed preview origin. Do not expose an unauthenticated paid synthesis
endpoint. Keep production domains and production environment variables unchanged.

## Narration behavior

The approved British voice is fixed on the server. A warm, unhurried storytelling
instruction and dialogue cues are added only to the speech request; story words
and displayed text remain unchanged. Literal bracket content is converted to
parentheses so it is spoken instead of being mistaken for delivery instructions.
Listen to full-length stories before approval; generated pronunciation and
expression are probabilistic and may differ from the initial Studio sample.

Successful Fish output is cached in process for 30 minutes, with a 32-entry,
32 MiB limit. Replays on the same process avoid another generation; cache is not
persistent or shared between server workers, and resets at restart. No story
text, credentials or provider error bodies are logged by the new module.

Timeouts, missing configuration and invalid audio use Joanna for the entire
story. Providers are not mixed partway through. `X-Story-TTS-Provider` identifies
the actual provider; review this to avoid mistaking fallback audio for Fish.
Phonics continues to use its original Polly handler.

## Validation

Run `python -m unittest discover -p 'test_story_speech.py' -v` and
`python -m py_compile main.py story_speech.py`.
Automated tests use provider doubles. A separate real API request on December 5
successfully returned MP3 audio from s3-pro-free with the selected British voice.
The test key has only TTS permissions, a seven-day expiry, and a cumulative $0.01
cap (the provider's minimum); no credits were purchased. Test a short story, a long
story, dialogue, literal brackets, repeats and a simulated provider outage.

Check the specific community voice's rights and API commercial terms before any
production release. Published provider pricing is $15 per million UTF-8 input
bytes for paid S3 Pro; narration directions add a small number of billable bytes.
Sources: https://docs.fish.audio/developer-guide/getting-started/quickstart and
https://docs.fish.audio/developer-guide/models-pricing/models/s3-pro

## Standalone review page

`preview_app.py` is an isolated test server, not the production app. Build with
`pip install -r requirements-preview.txt` and start with
`uvicorn preview_app:app --host 0.0.0.0 --port 10000`. It needs only FISH_API_KEY
and PREVIEW_ACCESS_CODE. The API model is fixed to s3-pro-free; it cannot select
paid models. The review form requires the access code for every generation,
allows up to eight tests per minute, and labels actual Polly fallback explicitly.
Its current-voice comparison requests the existing YSW /tts endpoint; this may
incur the same small Polly synthesis charge as normal playback. It does not
update that endpoint or its production configuration. The trial page limits
input to 12,000 characters, independently of production allowances.

Run all 18 offline tests with `python -m unittest discover -p 'test_*.py' -v`.
