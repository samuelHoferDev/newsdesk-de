"""Fine-tune German DistilBERT to classify news articles into newspaper sections.

Run from the project root:
    python -m src.newsdesk.train --limit 200          # quick trial run on 200 articles
    python -m src.newsdesk.train                      # full training (max_length 256)
    python -m src.newsdesk.train --max-length 512     # more context, about 4× slower
"""

import argparse
import json
from pathlib import Path
import torch

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from src.newsdesk.data import SEED, label_names, load_splits
from src.newsdesk.tokenize import MODEL_ID, load_tokenizer, tokenize_splits

OUTPUT_DIR = Path("outputs")


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """Same metrics as the baseline, so the comparison is fair.

    The model returns logits: 9 raw scores per article, one per section.
    The section with the highest score is the prediction.
    """
    logits = eval_pred.predictions
    labels = eval_pred.label_ids

    predictions = np.argmax(logits, axis=1) # index of the highest score in each row

    return {
        "accuracy": round(accuracy_score(labels, predictions), 4),
        "macro_f1": round(f1_score(labels, predictions, average="macro"), 4),
    }

def parse_args() -> argparse.Namespace:
    """Settings that can be changed from the command line without editing the code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-length", type=int, default=256, help="tokens per article; the rest is cut off")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--output-dir", default="models/newsdesk-de", help="where the final model is saved")
    parser.add_argument("--limit", type=int, default=None, help="train on only this many articles (trial run)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    splits = load_splits()
    if args.limit:
        splits["train"] = splits["train"].shuffle(seed=SEED).select(range(args.limit))
        splits["validation"] = splits["validation"].select(range(min(args.limit, len(splits["validation"]))))
        
    names = label_names(splits)

    tokenizer = load_tokenizer()
    tokenized = tokenize_splits(splits=splits, tokenizer=tokenizer, max_length=args.max_length)
    
    # load the pre-trained model with a new 9-way classification head:
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(names),
        id2label={i: name for i, name in enumerate(names)},
        label2id={name: i for i, name in enumerate(names)},
    )

    training_args = TrainingArguments(
        output_dir="outputs/checkpoints",     # intermediate checkpoints, in .gitignore
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,   # evaluation needs less memory
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=0.1,                     # a float below 1 means "10% of all steps"
        eval_strategy="epoch",                # measure on validation after every epoch
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,                   # keep only one checkpoint on disk
        logging_steps=50,
        seed=SEED,
        report_to="none",                     # no external logging service
        fp16=torch.cuda.is_available(),       # 16-bit math on the GPU: about 2× faster, half the memory
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,           # saved together with the model
        data_collator=DataCollatorWithPadding(tokenizer),   # dynamic padding per batch
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Validation scores of the best epoch (load_best_model_at_end)
    scores = trainer.evaluate()
    print(f"Validation: accuracy {scores['eval_accuracy']:.1%}, macro F1 {scores['eval_macro_f1']:.1%}")

    trainer.save_model(args.output_dir)  # model weights, config and tokenizer

    # One file per max_length, so the 256 and 512 runs don't overwrite each other
    OUTPUT_DIR.mkdir(exist_ok=True)
    result = {
        "accuracy": scores["eval_accuracy"],
        "macro_f1": scores["eval_macro_f1"],
        "max_length": args.max_length,
        "epochs": args.epochs,
    }
    (OUTPUT_DIR / f"model_validation_{args.max_length}.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()