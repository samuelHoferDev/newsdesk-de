"""Print a quick overview of the data: sizes, categories, text lengths and one example.

Run from the project root:  python -m scripts.explore
"""

from collections import Counter

from src.newsdesk.data import label_names, load_splits


def main() -> None:
    splits = load_splits()
    names = label_names(splits)  # list of category names, index = label number

    # How many examples each split has
    print("Examples per split")
    for split_name in ("train", "validation", "test"):
        print(f"  {split_name:<10} {len(splits[split_name]):>5}")

    # How often each category appears in train, biggest first
    print("\nCategories in train")
    counts = Counter(splits["train"]["label"])
    total = len(splits["train"])
    for label, count in counts.most_common():
        print(f"  {names[label]:<13} {count:>5}  ({count / total:.1%})")

    # Text length in words
    lengths = sorted(len(text.split()) for text in splits["train"]["text"])
    median = lengths[len(lengths) // 2]
    print(f"\nWords per article: shortest {lengths[0]}, median {median}, longest {lengths[-1]}")

    # One example, to check that text and category fit together
    example = splits["train"][0]
    print(f"\nExample ({names[example['label']]}):")
    print(example["text"][:300] + "…")


if __name__ == "__main__":
    main()