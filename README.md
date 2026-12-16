# newsdesk-de

Classifies German news articles into 9 newspaper sections
(Sport, Wirtschaft, Inland, International, Kultur, Wissenschaft, Web, Etat, Panorama)
with a fine-tuned DistilBERT model.

**[Try the live demo](https://samuelhoferdev.github.io/newsdesk-de/)** ·
**[Model on Hugging Face](https://huggingface.co/samuelHoferDev/newsdesk-de)**

| | Accuracy | Macro F1 |
|---|---|---|
| DistilBERT (this model) | **89.7 %** | **89.6 %** |
| TF-IDF + Logistic Regression baseline | 87.1 % | 87.6 % |

*Held-out test set of 10kGNAD (1,028 articles), evaluated once.*

## Live demo

The [demo](https://samuelhoferdev.github.io/newsdesk-de/) runs **entirely in your browser**:
the model was exported to ONNX, quantized to 8 bit (~70 MB) and is loaded with
[transformers.js](https://huggingface.co/docs/transformers.js). No server is involved,
so the text you paste never leaves your computer. The page itself is
[`docs/index.html`](docs/index.html), served by GitHub Pages.

For a local Python demo with Gradio: `pip install gradio` and `python app.py`.

## What it does

- **Fine-tuned model:** `distilbert-base-german-cased`, trained with Hugging Face Transformers
  on 8,320 articles from the Austrian newspaper DER Standard
- **Honest comparison:** measured against a TF-IDF + logistic regression baseline, both evaluated
  on the same test set, exactly once
- **Fair metrics:** the sections are imbalanced (Kultur is three times rarer than Panorama),
  so results are reported as accuracy and macro F1, per section and as a confusion matrix
- **Published model** on the Hugging Face Hub with a model card _(coming soon)_
- **Live demo** with Gradio on Hugging Face Spaces _(coming soon)_

## Results

Models were compared on the validation split; only the chosen model (max length 512) was then
evaluated on the test split, once.

| Model                          | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| ------------------------------ | ------------------- | ------------------- | ------------- | ------------- |
| TF-IDF + logistic regression   | 85.5%               | 85.0%               | 87.1%         | 87.6%         |
| DistilBERT, max length 256     | 89.4%               | 88.5%               | –             | –             |
| **DistilBERT, max length 512** | **90.0%**           | **89.6%**           | **89.7%**     | **89.6%**     |

- **Fine-tuning beats the baseline by 2.6 points** accuracy on the test set. Validation suggested
  a bigger gap (4.5 points); the test set is the honest number.
- **More context barely helps:** doubling the input from 256 to 512 tokens doubled the training time
  and gained 0.6 points on validation, which is within noise. The headline and first paragraph
  usually give the section away.
- **No overfitting to validation:** 90.0% on validation, 89.7% on the unseen test set.

![Confusion matrix on the test set](docs/confusion_matrix.png)

Sport (99%) and Web (95%) are recognized almost perfectly: their vocabulary is distinctive.
The weakest section is Panorama (84%), DER Standard's "miscellaneous" section; it also attracts
4–6% of the articles from most other sections. Most errors are overlaps a human editor could
argue about too: Wirtschaft vs. Inland (budget and tax policy), International vs. Panorama
(crime and accidents abroad). The smallest section, Kultur, still reaches 89%.

| Section       | Precision | Recall | F1    |
| ------------- | --------- | ------ | ----- |
| Sport         | 0.975     | 0.992  | 0.983 |
| Web           | 0.964     | 0.952  | 0.958 |
| Wissenschaft  | 0.869     | 0.930  | 0.898 |
| Kultur        | 0.906     | 0.889  | 0.897 |
| Wirtschaft    | 0.887     | 0.887  | 0.887 |
| International | 0.897     | 0.861  | 0.878 |
| Etat          | 0.891     | 0.851  | 0.870 |
| Inland        | 0.832     | 0.873  | 0.852 |
| Panorama      | 0.834     | 0.839  | 0.837 |

## Data

[10k German News Articles (10kGNAD)](https://huggingface.co/datasets/community-datasets/gnad10):
10,273 articles from DER Standard, each labeled with one section by the paper's moderators.

| Split      | Articles                                            |
| ---------- | --------------------------------------------------- |
| Train      | 8,320                                               |
| Validation | 925 (10% of the original training data, stratified) |
| Test       | 1,028 (used once, at the end)                       |

Sections: Web · Panorama · International · Wirtschaft · Sport · Inland · Etat · Wissenschaft · Kultur

A typical article is 441 tokens long; 42% are longer than DistilBERT's limit of 512 tokens and are cut off.

## Training

| Setting       | Value                                                            |
| ------------- | ---------------------------------------------------------------- |
| Base model    | `distilbert/distilbert-base-german-cased` (66M parameters)       |
| Epochs        | 3, keeping the epoch with the best validation macro F1           |
| Learning rate | 5e-5, 10% warmup, weight decay 0.01                              |
| Batch size    | 16                                                               |
| Max length    | 512 tokens                                                       |
| Hardware      | Google Colab, NVIDIA T4, mixed precision (fp16): about 6 minutes |

## Project structure

```
newsdesk-de/
├── src/newsdesk/
│   ├── data.py         load the dataset, split off validation
│   ├── baseline.py     TF-IDF + logistic regression
│   ├── tokenize.py     tokenizer and truncation
│   ├── train.py        fine-tuning with the Hugging Face Trainer
│   └── evaluate.py     final test evaluation and confusion matrix
├── scripts/
│   ├── explore.py      overview of the data
│   └── token_lengths.py
├── app.py              Gradio demo
└── docs/               images for this README
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m scripts.explore              # overview of the data
python -m src.newsdesk.baseline        # baseline, a few seconds
python -m src.newsdesk.train --max-length 512   # fine-tuning; use a GPU (e.g. Colab)
python -m src.newsdesk.evaluate --model-dir models/newsdesk-de --max-length 512
```

## Tech stack

Python · PyTorch · Hugging Face Transformers & Datasets · scikit-learn · Gradio · Google Colab

## Limitations

- Trained on one newspaper (DER Standard) from 2015–2016: other outlets, styles or newer topics may work less well.
- German only.
- Only the first 512 tokens of an article are read.
- "Etat" is DER Standard's media section; most other papers don't have it.

## License

The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
(non-commercial, share alike). Models trained on it carry the same license.
