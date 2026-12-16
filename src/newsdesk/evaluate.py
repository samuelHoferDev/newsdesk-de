"""Final evaluation on the test split: run exactly once, with the model chosen on validation.

Prints accuracy, macro F1 and a per-section report for the fine-tuned model and the baseline,
and saves a confusion matrix image for the README.

Run from the project root:
    python -m src.newsdesk.evaluate --model-dir /content/drive/MyDrive/newsdesk-de/model-512 --max-length 512
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into files, no window needed (Colab, servers)
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.newsdesk.baseline import build_pipeline
from src.newsdesk.data import label_names, load_splits
from src.newsdesk.tokenize import tokenize_splits


def scores(labels, predictions) -> dict[str, float]:
    """Accuracy and macro F1, rounded to 4 decimals (same as in training)."""
    return {
        "accuracy": round(accuracy_score(labels, predictions), 4),
        "macro_f1": round(f1_score(labels, predictions, average="macro"), 4),
    }


def predict_with_model(model_dir: str, splits, max_length: int) -> np.ndarray:
    """Predicted label for every test article, using the saved fine-tuned model."""
    # Both come from the folder that trainer.save_model wrote
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    tokenized = tokenize_splits(splits, tokenizer, max_length)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="outputs/eval", report_to="none", per_device_eval_batch_size=32),
        data_collator=DataCollatorWithPadding(tokenizer),  # dynamic padding per batch
    )
    output = trainer.predict(tokenized["test"])
    return np.argmax(output.predictions, axis=-1)  # index of the highest score = predicted section


def predict_with_baseline(splits) -> np.ndarray:
    """Train the baseline on train and predict the test split, for a fair comparison."""
    model = build_pipeline()
    model.fit(splits["train"]["text"], splits["train"]["label"])  # texts AND labels
    return model.predict(list(splits["test"]["text"]))             # the pipeline's own predict


def save_confusion_matrix(labels, predictions, names: list[str], path: Path) -> None:
    """Rows: true section, columns: predicted section. Each row is normalized to 1,
    so big and small sections are comparable."""
    matrix = confusion_matrix(labels, predictions, normalize="true")

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=names).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False, xticks_rotation=45
    )
    ax.set_title("Test set, share of each true section")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="folder of the chosen fine-tuned model")
    parser.add_argument("--max-length", type=int, required=True, help="the max_length the model was trained with")
    parser.add_argument("--results-dir", default="outputs", help="where to write test_results.json")
    args = parser.parse_args()

    splits = load_splits()
    names = label_names(splits)
    labels = np.array(splits["test"]["label"])

    model_predictions = predict_with_model(args.model_dir, splits, args.max_length)
    baseline_predictions = predict_with_baseline(splits)

    # Predictions are 1028 labels; the scores are what we compare
    model_scores = scores(labels, model_predictions)
    baseline_scores = scores(labels, baseline_predictions)
    print(f"Model on test:    accuracy {model_scores['accuracy']:.1%}, macro F1 {model_scores['macro_f1']:.1%}")
    print(f"Baseline on test: accuracy {baseline_scores['accuracy']:.1%}, macro F1 {baseline_scores['macro_f1']:.1%}")

    # Precision, recall and F1 per section for the model
    print(classification_report(labels, model_predictions, target_names=names, digits=3))

    save_confusion_matrix(labels, model_predictions, names, Path("docs/confusion_matrix.png"))

    # Save the final numbers; with --results-dir on Google Drive they survive a Colab restart
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    results = {"model": model_scores, "baseline": baseline_scores, "max_length": args.max_length}
    (results_dir / "test_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved {results_dir / 'test_results.json'} and docs/confusion_matrix.png")


if __name__ == "__main__":
    main()