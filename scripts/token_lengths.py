"""How long are the articles in tokens, and how many would be cut at 256 or 512?

Run from the project root:  python -m scripts.token_lengths
"""

from src.newsdesk.data import load_splits
from src.newsdesk.tokenize import load_tokenizer


def main() -> None:
    splits = load_splits()
    tokenizer = load_tokenizer()

    # How a sentence is split into pieces
    sample = "Der Brandanschlag in Salzhemmendorf beschäftigt das Landgericht Hannover."
    print(tokenizer.tokenize(sample))
    print(tokenizer(sample)["input_ids"])

    # Token length of every training article (without truncation)
    texts = list(splits["train"]["text"])
    lengths = sorted(len(ids) for ids in tokenizer(texts)["input_ids"])

    median = lengths[len(lengths) // 2]
    print(median)

    # Which share of articles would be cut off at each limit
    for limit in (128, 256, 512):
        share = sum(1 for n in lengths if n > limit) / len(lengths)
        print(f"Longer than {limit:>3} tokens: {share:.1%} of articles")


if __name__ == "__main__":
    main()