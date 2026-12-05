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
Tests use provider doubles and cannot establish real API permissions or voice
quality. A live preview still requires a Fish API key. Test a short story, a long
story, dialogue, literal brackets, repeats and a simulated provider outage.

Check the specific community voice's rights and API commercial terms before any
production release. Published provider pricing is $15 per million UTF-8 input
bytes for paid S3 Pro; narration directions add a small number of billable bytes.
Sources: https://docs.fish.audio/developer-guide/getting-started/quickstart and
https://docs.fish.audio/developer-guide/models-pricing/models/s3-pro
