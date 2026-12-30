# AI voice translator in Python with AssemblyAI

Record a clip, hear it back in another language. The whole pipeline runs on AssemblyAI:

1. **Transcribe** with AssemblyAI STT 3.7 Realtime (`assemblyai-stt-3-7-realtime`) over the streaming API.
2. **Translate** each final turn on the same WebSocket with the `llm_gateway` connection parameter, which sends the turn to [LLM Gateway](https://www.assemblyai.com/products/llm-gateway) with your prompt and returns an `LLMGatewayResponse` message.
3. **Speak** the translation with AssemblyAI-TTS-1.1 (`assemblyai-tts-1-1`) and get a WAV file back, in the default AssemblyAI voice of the target language or in a voice you cloned.

This is the companion repo for the tutorial [How to build an AI voice translator in Python](https://www.assemblyai.com/blog/ai-voice-translator-python).

## What's in the repo

| File | What it does |
|------|--------------|
| `translator.py` | The pipeline: resample the clip to 16 kHz PCM, stream it to STT 3.7 Realtime with `llm_gateway`, collect the translation of every turn, and synthesize it with TTS-1.1 |
| `simple_translator.py` | A `gr.Interface` app: speak in any language STT 3.7 Realtime supports, hear it back in Spanish |
| `voice_translator.py` | A `gr.Blocks` app: pick one of six target languages (TTS-1.1 speaks 25), and optionally paste a cloned voice ID |
| `tests/test_pipeline.py` | Offline tests with a fake streaming session and a fake TTS client (no API key or network) |
| `requirements.txt` | `assemblyai` 1.10.1, `gradio`, `numpy`, `python-dotenv` |
| `.env.example` | `ASSEMBLYAI_API_KEY` and the optional `ASSEMBLYAI_VOICE_ID` |

## Quick start

Requires Python 3.10 or later (Gradio's minimum) and an AssemblyAI API key.

```bash
git clone https://github.com/kelsey-aai/ai-voice-translator-python
cd ai-voice-translator-python

python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # then set ASSEMBLYAI_API_KEY in .env
python simple_translator.py
```

Open the local URL Gradio prints, allow microphone access, record a sentence and submit. For the language picker and cloned-voice field, run `python voice_translator.py`.

While you edit the code, run `gradio simple_translator.py` instead of `python simple_translator.py`. Gradio then reloads the app every time you save.

## How it works

- **Why a streaming session for a recorded clip?** One WebSocket returns both the transcript and the translation, so there's no upload, no polling and no second API call. The clip is sent in 50 ms chunks at real-time pace, the way a microphone would send it, so a 10-second clip takes about 10 seconds to stream.
- **Ending the last turn.** After the last chunk, the app sends `ForceEndpoint`, which ends the turn in progress right away. It then waits until every non-empty final turn has its `LLMGatewayResponse` (matched by `turn_order`), up to 10 seconds, and closes the session.
- **The prompt.** `{{turn}}` and `{{history_3}}` are template variables the server fills in for every final turn. The prompt tells the model to translate "from whatever language is spoken", so the speaker can use any language STT 3.7 Realtime transcribes.
- **Voices.** With no voice ID, each language uses its default AssemblyAI voice from the [Voices docs](https://www.assemblyai.com/docs/tts/voices): `aai-montgomery` (English), `aai-antonioluis` (Spanish), `aai-donatien` (French), `aai-magdalena` (German), `aai-giada` (Italian), `aai-nelson` (Portuguese).
- **More languages.** TTS-1.1 speaks 25 languages, and the app offers six of them. To add another, add its language name and a voice ID from the voice library to `VOICES` in `translator.py`.
- **Your own voice.** Clone a voice in the [voice catalog](https://www.assemblyai.com/dashboard/text-to-speech/voices) and put its ID in `ASSEMBLYAI_VOICE_ID`. The docs say a voice usually sounds best in its own language, so expect lower quality when your clone speaks a language you didn't record it in. Cloned voices belong to the data zone they were created in; this app uses the US host. See [Voice cloning](https://www.assemblyai.com/docs/tts/cloned-voices) for consent and the 60-day consent period.

## Billing

- AssemblyAI STT 3.7 Realtime: $0.30/hr of streaming session time.
- LLM Gateway: billed per token at the rate of the model you choose. See [Available models](https://www.assemblyai.com/docs/llm-gateway/available-models).
- AssemblyAI-TTS-1.1: $15 per 1M characters.

See [pricing](https://www.assemblyai.com/pricing).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests replace the streaming client and the TTS client with fakes, so they check the pipeline logic (resampling, prompt template, connection parameters, turn and translation matching, voice selection, WAV output) without an API key.

## Make it live

To translate as you speak instead of after you stop, stream the microphone into the same `llm_gateway` session and speak each translation over one TTS WebSocket session. The [real-time speech translation tutorial](https://www.assemblyai.com/blog/real-time-speech-translation) walks through that build.
