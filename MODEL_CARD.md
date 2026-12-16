---
language: de
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert/distilbert-base-german-cased
datasets:
  - community-datasets/gnad10
metrics:
  - accuracy
  - f1
tags:
  - news
  - topic-classification
  - german
---

# newsdesk-de

Classifies German news articles into newspaper sections such as Sport, Wirtschaft or Kultur.
Fine-tuned from German DistilBERT on 8,320 articles from the Austrian newspaper DER Standard.
**89.7% accuracy** on 1,028 unseen test articles.

## Sections

Web · Panorama · International · Wirtschaft · Sport · Inland · Etat · Wissenschaft · Kultur

## Usage

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="samuelHoferDev/newsdesk-de")
classifier("Rapid gewinnt das Wiener Derby gegen die Austria.", truncation=True)
# [{'label': 'Sport', 'score': 0.99}]
```

Pass `top_k=None` to get the probability of all nine sections.

## Training

| Setting       | Value                                                                                                                                                    |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Base model    | `distilbert/distilbert-base-german-cased` (66M parameters)                                                                                               |
| Data          | [10kGNAD](https://huggingface.co/datasets/community-datasets/gnad10): 8,320 train, 925 validation (stratified from the original train split), 1,028 test |
| Epochs        | 3, keeping the epoch with the best validation macro F1                                                                                                   |
| Learning rate | 5e-5, 10% warmup, weight decay 0.01                                                                                                                      |
| Batch size    | 16                                                                                                                                                       |
| Max length    | 512 tokens                                                                                                                                               |
| Hardware      | NVIDIA T4 (Google Colab), mixed precision, about 6 minutes                                                                                               |

## Results

Models were compared on the validation split. Only this model was then evaluated on the test split, once.

| Model                                       | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
| ------------------------------------------- | ------------------- | ------------------- | ------------- | ------------- |
| TF-IDF + logistic regression                | 85.5%               | 85.0%               | 87.1%         | 87.6%         |
| DistilBERT, max length 256                  | 89.4%               | 88.5%               | –             | –             |
| **DistilBERT, max length 512 (this model)** | **90.0%**           | **89.6%**           | **89.7%**     | **89.6%**     |

Fine-tuning beats a strong TF-IDF baseline by 2.6 points accuracy on the test set. Doubling the
context from 256 to 512 tokens doubled the training time and gained 0.6 points on validation,
which is within noise: the headline and first paragraph usually give the section away.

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

![Confusion matrix](https://raw.githubusercontent.com/samuelHoferDev/newsdesk-de/main/docs/confusion_matrix.png)

Most errors are overlaps a human editor could argue about too: Panorama, DER Standard's
"miscellaneous" section, attracts 4–6% of the articles from most other sections;
Wirtschaft and Inland overlap on budget and tax policy.

## Limitations

- Trained on one newspaper, DER Standard, with articles mostly from 2015–2016. Other outlets,
  writing styles or newer topics may be classified less reliably.
- German only.
- Only the first 512 tokens of an article are read.
- "Etat" is DER Standard's media section; most other newspapers don't have it.
- Not meant for automated decisions about content without human review.

## License

Trained on [10kGNAD](https://huggingface.co/datasets/community-datasets/gnad10), which is licensed
CC BY-NC-SA 4.0, so this model carries the same license: non-commercial use only, share alike.

## Code

Training and evaluation code: [github.com/samuelHoferDev/newsdesk-de](https://github.com/samuelHoferDev/newsdesk-de)
