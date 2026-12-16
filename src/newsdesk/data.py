"""Load the 10k German News Articles dataset (DER Standard) from the Hugging Face Hub.

The Hub provides only a train and a test split. We cut a validation split out of the
training data, so the test split is looked at exactly once, at the very end.
"""

from datasets import DatasetDict, load_dataset

DATASET_ID = "community-datasets/gnad10"
SEED = 42  # fixed, so everyone gets exactly the same split


def load_splits(validation_size: float = 0.1) -> DatasetDict:
    """Return train, validation and test splits.

    Args:
        validation_size: share of the original training data used for validation.

    Returns:
        A DatasetDict with the keys "train", "validation" and "test".
        Each example has a "text" (str) and a "label" (int).
    """

    raw = load_dataset(DATASET_ID)

    split = raw["train"].train_test_split(
        test_size=validation_size, seed=SEED, stratify_by_column="label"
    )

    return DatasetDict(
        train=split["train"],
        validation=split["test"],
        test=raw["test"]
    )


def label_names(splits: DatasetDict) -> list[str]:
    """Category names in label order, e.g. ["Web", "Panorama", ...]."""
    return splits["train"].features["label"].names