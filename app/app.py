"""Gradio demo: Kiswahili sentiment classifier (fine-tuned AfroXLMR-base)."""
import gradio as gr
from transformers import pipeline

# Hugging Face Hub id (or local folder) of your fine-tuned model
MODEL_PATH = "dgichuru/afroxlmr-base-swahili-sentiment"  # Hub id, or a local folder path

clf = pipeline("text-classification", model=MODEL_PATH, tokenizer=MODEL_PATH, top_k=None)

def predict(text: str):
    if not text.strip():
        return {}
    return {r["label"]: float(r["score"]) for r in clf(text)[0]}

examples = [
    "Huduma ya Safaricom leo ni mbovu sana, nimechoka kusubiri.",
    "Asante sana kwa msaada wenu, mmefanya kazi nzuri!",
    "Mkutano utafanyika kesho saa nne asubuhi.",
    "Hii app ni poa sana bro, imenisaidia kweli.",
]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=3, label="Kiswahili / Sheng text"),
    outputs=gr.Label(num_top_classes=3, label="Predicted sentiment"),
    examples=examples,
    title="Kiswahili Sentiment Analysis",
    description="Fine-tuned AfroXLMR-base on AfriSenti (Swahili). Labels: negative, neutral, positive.",
)

if __name__ == "__main__":
    demo.launch()
