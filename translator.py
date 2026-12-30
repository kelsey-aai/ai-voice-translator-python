"""Voice translation pipeline on AssemblyAI.

1. AssemblyAI STT 3.7 Realtime transcribes the clip over the streaming API.
2. The llm_gateway connection parameter translates each final turn on the
   same WebSocket (LLM Gateway, one LLMGatewayResponse per turn).
3. AssemblyAI TTS-1.1 speaks the translation and returns a WAV file.
"""

import os
import tempfile
import threading
import time

import assemblyai as aai
import numpy as np
from assemblyai.streaming.v3 import (
    LLMGatewayResponseEvent,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    TurnEvent,
)
from assemblyai.streaming.v3.models import LLMGatewayConfig, LLMGatewayMessage

STT_MODEL = "assemblyai-stt-3-7-realtime"
TRANSLATION_MODEL = "qwen3.5-4b-32k-fast"
SAMPLE_RATE = 16000
CHUNK_MS = 50
MAX_CLIP_SECONDS = 120
TRANSLATION_TIMEOUT_S = 10


def api_key() -> str:
    key = os.environ.get("ASSEMBLYAI_API_KEY")
    if not key:
        raise RuntimeError("Set ASSEMBLYAI_API_KEY in your environment or .env file.")
    return key


def to_pcm16(sample_rate: int, samples: np.ndarray) -> bytes:
    """Convert a Gradio (sample_rate, numpy array) clip to 16 kHz mono 16-bit PCM."""
    samples = np.asarray(samples)
    if samples.ndim == 2:  # stereo -> mono
        samples = samples.mean(axis=1)
    if np.issubdtype(samples.dtype, np.integer):
        samples = samples.astype(np.float32) / 32768.0
    else:
        samples = samples.astype(np.float32)

    if sample_rate != SAMPLE_RATE:
        duration = len(samples) / sample_rate
        target_len = int(duration * SAMPLE_RATE)
        old_t = np.linspace(0.0, duration, num=len(samples), endpoint=False)
        new_t = np.linspace(0.0, duration, num=target_len, endpoint=False)
        samples = np.interp(new_t, old_t, samples)

    samples = np.clip(samples, -1.0, 1.0)
    return (samples * 32767).astype("<i2").tobytes()


def paced_chunks(pcm: bytes):
    """Yield 50 ms chunks at real-time pace, the way a microphone would."""
    step = SAMPLE_RATE * 2 * CHUNK_MS // 1000
    for start in range(0, len(pcm), step):
        yield pcm[start : start + step]
        time.sleep(CHUNK_MS / 1000)


# {{history_3}} and {{turn}} are filled in by the server for every final turn.
# Leave them exactly as written. TARGET is replaced in build_prompt().
PROMPT_TEMPLATE = (
    "You are translating a short voice recording into TARGET.\n"
    "Earlier in the recording: {{history_3}}\n\n"
    "Translate the next turn from whatever language is spoken into natural TARGET. "
    "Reply with only the TARGET translation of this turn, with no preamble: {{turn}}"
)


def build_prompt(target_language: str) -> str:
    return PROMPT_TEMPLATE.replace("TARGET", target_language.capitalize())


def transcribe_and_translate(pcm: bytes, target_language: str) -> tuple[str, str]:
    """Stream a clip through STT 3.7 Realtime and return (transcript, translation)."""
    finals: dict[int, str] = {}
    translations: dict[int, str] = {}
    open_turns: set[int] = set()
    errors: list[str] = []
    changed = threading.Condition()

    def on_turn(client, event: TurnEvent):
        with changed:
            if not event.end_of_turn:
                if event.transcript.strip():
                    open_turns.add(event.turn_order)
                return
            open_turns.discard(event.turn_order)
            if event.transcript.strip():  # noise can produce an empty final
                finals[event.turn_order] = event.transcript
            changed.notify_all()

    def on_translation(client, event: LLMGatewayResponseEvent):
        text = event.data["choices"][0]["message"]["content"].strip()
        with changed:
            translations[event.turn_order] = text
            changed.notify_all()

    def on_error(client, error: RealTimeError):
        with changed:
            errors.append(str(error))
            changed.notify_all()

    client = RealTimeTranscriber(
        RealTimeTranscriberOptions(api_key=api_key(), api_host="streaming.assemblyai.com")
    )
    client.on(RealTimeEvents.Turn, on_turn)
    client.on(RealTimeEvents.LLMGatewayResponse, on_translation)
    client.on(RealTimeEvents.Error, on_error)

    client.connect(
        RealTimeParameters(
            sample_rate=SAMPLE_RATE,
            speech_model=STT_MODEL,
            llm_gateway=LLMGatewayConfig(
                model=TRANSLATION_MODEL,
                messages=[LLMGatewayMessage(role="user", content=build_prompt(target_language))],
                max_tokens=400,
            ),
        )
    )

    try:
        client.stream(paced_chunks(pcm))
        time.sleep(0.3)  # let the last audio reach the server
        client.force_endpoint()  # end the last turn now instead of waiting for silence

        def done() -> bool:
            return bool(errors) or (not open_turns and set(finals) <= set(translations))

        with changed:
            changed.wait_for(done, timeout=TRANSLATION_TIMEOUT_S)
    finally:
        client.disconnect(terminate=True)

    if errors:
        raise RuntimeError(f"Streaming error: {errors[0]}")

    order = sorted(finals)
    transcript = " ".join(finals[i] for i in order)
    # A turn whose gateway call failed has no translation; skip it.
    translation = " ".join(translations[i] for i in order if i in translations)
    return transcript, translation


# The default AssemblyAI voice for each target language the app offers
# (https://www.assemblyai.com/docs/tts/voices#the-default-voice).
# TTS-1.1 speaks 25 languages; this app offers six. To add one, add its
# language name and a voice ID from the voice library to this map.
VOICES = {
    "english": "aai-montgomery",
    "spanish": "aai-antonioluis",
    "french": "aai-donatien",
    "german": "aai-magdalena",
    "italian": "aai-giada",
    "portuguese": "aai-nelson",
}


def speak(text: str, language: str, voice_id: str | None = None) -> str:
    """Speak text with AssemblyAI TTS-1.1 and return the path of a WAV file."""
    config = aai.TTSConfig(
        voice_id=voice_id or VOICES[language],
        language=language,
        container=aai.TTSContainer.wav,
    )
    response = aai.TextToSpeech(api_key=api_key()).synthesize(text, config)
    fd, path = tempfile.mkstemp(suffix=".wav")
    with os.fdopen(fd, "wb") as f:
        f.write(response.audio)
    return path


def translate_clip(clip, target_language: str, voice_id: str | None = None):
    """Gradio entry point: (sample_rate, samples) -> (transcript, translation, wav path)."""
    if clip is None:
        raise ValueError("Record or upload a clip first.")
    sample_rate, samples = clip
    if len(samples) / sample_rate > MAX_CLIP_SECONDS:
        raise ValueError(f"Keep clips under {MAX_CLIP_SECONDS} seconds.")

    language = target_language.lower()
    transcript, translation = transcribe_and_translate(to_pcm16(sample_rate, samples), language)
    if not translation:
        return transcript, "", None
    return transcript, translation, speak(translation, language, voice_id or None)
