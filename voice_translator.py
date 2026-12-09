"""Pick a target language and, optionally, your own cloned voice."""

import os

import gradio as gr
from dotenv import load_dotenv

from translator import VOICES, translate_clip

load_dotenv()

LANGUAGES = [name.capitalize() for name in VOICES]  # six of the 25 languages TTS-1.1 speaks; add more in translator.VOICES

with gr.Blocks(title="AI voice translator") as demo:
    gr.Markdown("## AI voice translator\nSpeak, pick a language, and hear the translation.")

    with gr.Row():
        with gr.Column():
            clip = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak")
            target = gr.Dropdown(LANGUAGES, value="Spanish", label="Translate into")
            voice = gr.Textbox(
                value=os.environ.get("ASSEMBLYAI_VOICE_ID", ""),
                label="Voice ID (optional)",
                placeholder="Blank = the language's default voice, or paste a cloned voice ID",
            )
            button = gr.Button("Translate", variant="primary")
        with gr.Column():
            transcript = gr.Textbox(label="What you said")
            translation = gr.Textbox(label="Translation")
            audio = gr.Audio(type="filepath", label="Translated audio")

    button.click(
        fn=translate_clip,
        inputs=[clip, target, voice],
        outputs=[transcript, translation, audio],
    )

if __name__ == "__main__":
    demo.launch()
