"""Gradio demo: paste a German news text and see which newspaper section it belongs to.

Locally:   set NEWSDESK_MODEL=models/model-512   then   python app.py
On Spaces: NEWSDESK_MODEL is not set, so the model is loaded from the Hugging Face Hub.
"""

import os

import gradio as gr
from transformers import pipeline

# A local folder while developing, the Hub model on Spaces
MODEL = os.environ.get("NEWSDESK_MODEL", "samuelHoferDev/newsdesk-de")
MAX_LENGTH = 512  # same as in training; longer texts are cut off

# Loaded once at startup, not on every request: loading takes a few seconds
classifier = pipeline("text-classification", model=MODEL)


def classify(text: str) -> dict[str, float]:
    """Probability of every section for one text, e.g. {"Sport": 0.94, "Panorama": 0.03, ...}.

    gr.Label turns this dict into bars. An empty input returns an empty dict.
    """
    if not text or not text.strip():
        return {}
    results = classifier(text, top_k=None, truncation=True, max_length=MAX_LENGTH)
    return {r["label"]: r["score"] for r in results}


# Short texts written for the demo; not copied from real articles
EXAMPLES = [
    ["Rapid gewinnt das Wiener Derby gegen die Austria nach einem späten Tor in der Nachspielzeit."],
    ["Die Europäische Zentralbank hebt den Leitzins erneut an, die Inflation im Euroraum bleibt hoch."],
    ["Der Nationalrat beschließt die Pensionserhöhung, die Opposition kritisiert die Finanzierung."],
    ["Forscher entdecken einen erdähnlichen Planeten in der habitablen Zone eines nahen Sterns."],
    ["Die Salzburger Festspiele eröffnen mit einer umjubelten Neuinszenierung von Mozarts Zauberflöte."],
    ["Ein neues Update des Smartphone-Betriebssystems schließt mehrere kritische Sicherheitslücken."],
]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=10, label="Article", placeholder="Paste a German news article here …"),
    outputs=gr.Label(num_top_classes=3, label="Section"),
    examples=EXAMPLES,
    title="newsdesk-de",
    description=(
        "Classifies German news articles into the nine sections of the Austrian newspaper DER Standard. "
        "Fine-tuned DistilBERT, 89.7% accuracy on unseen test articles. "
        "[Model](https://huggingface.co/samuelHoferDev/newsdesk-de) · "
        "[Code](https://github.com/samuelHoferDev/newsdesk-de)"
    ),
    flagging_mode="never",  # no "Flag" button that would store user inputs
)

if __name__ == "__main__":
    demo.launch()