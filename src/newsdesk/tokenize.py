"""Turn article texts into token ids for the transformer.

Every model has its own tokenizer, the one it was pre-trained with; using a different
one would give the numbers a completely different meaning.
"""

from datasets import DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase

MODEL_ID = "distilbert/distilbert-base-german-cased"


def load_tokenizer() -> PreTrainedTokenizerBase:
    """The tokenizer that belongs to MODEL_ID (downloaded once, then cached)."""
    return AutoTokenizer.from_pretrained(MODEL_ID)


def tokenize_splits(splits: DatasetDict, tokenizer: PreTrainedTokenizerBase, max_length: int) -> DatasetDict:
    """Add input_ids and attention_mask to every example, cut off after max_length tokens.

    No padding here: each training batch is padded to its own longest example later
    (dynamic padding), which is much faster than padding everything to max_length.
    The raw text column is removed, the model only needs the numbers and the label.
    """

    def tokenize_batch(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return splits.map(tokenize_batch, batched=True, remove_columns=["text"])