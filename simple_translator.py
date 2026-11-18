"""Record a clip, hear it back in Spanish."""

import gradio as gr
from dotenv import load_dotenv

from translator import translate_clip

load_dotenv()


def translate_to_spanish(clip):
    return translate_clip(clip, "spanish")


demo = gr.Interface(
    fn=translate_to_spanish,
    inputs=gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak"),
    outputs=[
        gr.Textbox(label="What you said"),
        gr.Textbox(label="Spanish"),
        gr.Audio(type="filepath", label="Spanish audio"),
    ],
    title="AI voice translator",
    description="Speak in any language STT 3.7 Realtime supports and hear it in Spanish.",
)

if __name__ == "__main__":
    demo.launch()
