"""Offline tests: no API key or network needed. Run with `python -m pytest tests`."""

import os
import sys
import threading
import urllib.parse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASSEMBLYAI_API_KEY", "test-key")

from assemblyai.streaming.v3 import (  # noqa: E402
    LLMGatewayResponseEvent,
    RealTimeEvents,
    TurnEvent,
)

import translator  # noqa: E402


def turn(order, text, final):
    return TurnEvent(
        type="Turn",
        turn_order=order,
        turn_is_formatted=final,
        end_of_turn=final,
        transcript=text,
        end_of_turn_confidence=1.0 if final else 0.1,
        words=[],
    )


def gateway(order, text):
    return LLMGatewayResponseEvent(
        type="LLMGatewayResponse",
        turn_order=order,
        transcript="",
        data={"choices": [{"index": 0, "message": {"role": "assistant", "content": f" {text} "}}]},
    )


class FakeTranscriber:
    """Plays back a scripted session: two turns, the second ended by ForceEndpoint."""

    last = None

    def __init__(self, options=None, **kwargs):
        self.handlers = {}
        self.params = None
        self.bytes_sent = 0
        self.terminated = False
        FakeTranscriber.last = self

    def on(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    def emit(self, event, payload):
        for handler in self.handlers.get(event, []):
            handler(self, payload)

    def connect(self, params):
        self.params = params

    def stream(self, chunks):
        for chunk in chunks:
            self.bytes_sent += len(chunk)
        self.emit(RealTimeEvents.Turn, turn(0, "Hello, how are", False))
        self.emit(RealTimeEvents.Turn, turn(0, "Hello, how are you?", True))
        self.emit(RealTimeEvents.Turn, turn(1, "", True))  # empty final from noise
        self.emit(RealTimeEvents.Turn, turn(2, "See you", False))
        # The translation for turn 0 arrives later, from another thread.
        threading.Timer(
            0.05, self.emit, (RealTimeEvents.LLMGatewayResponse, gateway(0, "Hola, ¿cómo estás?"))
        ).start()

    def force_endpoint(self):
        self.emit(RealTimeEvents.Turn, turn(2, "See you tomorrow.", True))
        threading.Timer(
            0.1, self.emit, (RealTimeEvents.LLMGatewayResponse, gateway(2, "Hasta mañana."))
        ).start()

    def disconnect(self, terminate=False):
        self.terminated = terminate


class FakeTTS:
    calls = []

    def __init__(self, **kwargs):
        pass

    def synthesize(self, text, config):
        FakeTTS.calls.append((text, config))
        return type("R", (), {"audio": b"RIFF....WAVEfake"})()


def test_to_pcm16_resamples_and_downmixes():
    sr = 48000
    stereo = (np.random.rand(sr, 2) * 2000).astype(np.int16)  # 1 s of stereo int16
    pcm = translator.to_pcm16(sr, stereo)
    assert len(pcm) == translator.SAMPLE_RATE * 2  # 1 s of 16 kHz 16-bit mono


def test_prompt_keeps_template_variables():
    prompt = translator.build_prompt("french")
    assert "{{turn}}" in prompt and "{{history_3}}" in prompt
    assert "French" in prompt and "TARGET" not in prompt


def test_connection_params_serialize_llm_gateway():
    from assemblyai.streaming.v3 import RealTimeParameters
    from assemblyai.streaming.v3.client import _build_uri
    from assemblyai.streaming.v3.models import LLMGatewayConfig, LLMGatewayMessage

    params = RealTimeParameters(
        sample_rate=16000,
        speech_model=translator.STT_MODEL,
        llm_gateway=LLMGatewayConfig(
            model=translator.TRANSLATION_MODEL,
            messages=[LLMGatewayMessage(role="user", content=translator.build_prompt("spanish"))],
            max_tokens=400,
        ),
    )
    query = urllib.parse.parse_qs(
        urllib.parse.urlparse(_build_uri("streaming.assemblyai.com", params)).query
    )
    assert query["speech_model"] == ["assemblyai-stt-3-7-realtime"]
    assert "qwen3.5-4b-32k-fast" in query["llm_gateway"][0]
    assert "{{turn}}" in query["llm_gateway"][0]


def test_translate_clip_end_to_end(monkeypatch):
    monkeypatch.setattr(translator, "RealTimeTranscriber", FakeTranscriber)
    monkeypatch.setattr(translator.aai, "TextToSpeech", FakeTTS)
    monkeypatch.setattr(translator, "CHUNK_MS", 1)

    clip = (16000, np.zeros(1600, dtype=np.int16))  # 0.1 s
    transcript, translation, wav_path = translator.translate_clip(clip, "Spanish")

    assert transcript == "Hello, how are you? See you tomorrow."
    assert translation == "Hola, ¿cómo estás? Hasta mañana."
    assert FakeTranscriber.last.params.speech_model == "assemblyai-stt-3-7-realtime"
    assert FakeTranscriber.last.terminated is True
    text, config = FakeTTS.calls[-1]
    assert text == translation
    assert config.voice_id == "aai-antonioluis"
    assert config.language == "spanish"
    with open(wav_path, "rb") as f:
        assert f.read().startswith(b"RIFF")


def test_cloned_voice_overrides_default(monkeypatch):
    monkeypatch.setattr(translator.aai, "TextToSpeech", FakeTTS)
    translator.speak("Bonjour.", "french", "my-cloned-voice")
    assert FakeTTS.calls[-1][1].voice_id == "my-cloned-voice"
    translator.speak("Hi.", "english")
    assert FakeTTS.calls[-1][1].voice_id == "aai-montgomery"


def test_gradio_apps_build():
    import simple_translator
    import voice_translator

    assert simple_translator.demo is not None
    assert voice_translator.demo is not None
