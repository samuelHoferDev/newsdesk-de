"""Baseline: TF-IDF word counts + logistic regression.

Trains in seconds and sets the bar the fine-tuned transformer has to beat.
Evaluated on the validation split only; the test split stays untouched until the end.

Run from the project root:  python -m src.newsdesk.baseline
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.newsdesk.data import load_splits

OUTPUT_DIR = Path("outputs")


def build_pipeline() -> Pipeline:
    """TF-IDF features followed by a logistic regression classifier.

    The pipeline learns its vocabulary only from the data passed to fit(),
    so nothing from the validation or test texts leaks into training.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),       # single words and word pairs
            min_df=2,                 # ignore words that appear in only one article
            max_features=100_000,     # keep the 100k most frequent terms
            sublinear_tf=True,        # 10 mentions are not 10× as important as 1
            )),
            ("clf", LogisticRegression(max_iter=1000, alpha=0.1)),  # alpha = 1/C: smaller = less regularization
        ])


def evaluate(model: Pipeline, texts: list[str], labels: list[int]) -> dict[str, float]:
    """Accuracy and macro F1, both rounded to 4 decimals.

    Macro F1 averages the F1 score of every category equally, so a small category
    like "Kultur" counts as much as a big one like "Panorama".
    """

    predictions = model.predict(texts)

    return {
        "accuracy": round(accuracy_score(labels, predictions), 4),
        "macro_f1": round(f1_score(labels, predictions, average="macro"), 4),
    }


def main() -> None:
    splits = load_splits()

    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])

    scores = evaluate(model, splits["validation"]["text"], splits["validation"]["label"])
    print(f"Baseline on validation: accuracy {scores['accuracy']:.1%}, macro F1 {scores['macro_f1']:.1%}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "baseline_validation.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()