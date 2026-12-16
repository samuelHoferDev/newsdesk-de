# newsdesk-de

> ⚠️ **Work in progress.** This project is not finished yet; parts described below are still being built.

Classifies German news articles into newspaper sections — Sport, Wirtschaft, Inland,
Kultur and more — with a fine-tuned German transformer model.

Paste any German news text into the demo and see which section it belongs to,
with a confidence score for each section.

## What it does

- **Fine-tuned model:** `distilbert-base-german-cased`, trained with Hugging Face Transformers
  on 10,000 articles from the Austrian newspaper DER Standard
- **Honest comparison:** measured against a simple TF-IDF + logistic regression baseline
- **Fair metrics:** the sections are imbalanced (Kultur is three times rarer than Panorama),
  so results are reported as accuracy and macro F1, plus a confusion matrix
- **Published model:** available on the Hugging Face Hub with a model card
- **Live demo:** a Gradio app on Hugging Face Spaces

## Sections

Web · Panorama · International · Wirtschaft · Sport · Inland · Etat · Wissenschaft · Kultur

## Data

[10k German News Articles (10kGNAD)](https://huggingface.co/datasets/community-datasets/gnad10):
10,273 articles from DER Standard, each labeled with one section by the paper's moderators.

| Split      | Articles                                            |
| ---------- | --------------------------------------------------- |
| Train      | 8,320                                               |
| Validation | 925 (10% of the original training data, stratified) |
| Test       | 1,028 (used once, at the end)                       |

## Tech stack

Python · PyTorch · Hugging Face Transformers & Datasets · scikit-learn · Gradio

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.explore       # overview of the data
```

## License

The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(non-commercial, share alike). Models trained on it carry the same license.
