"""Upload the trained model and its model card to the Hugging Face Hub.

Needs a write token: run huggingface_hub.notebook_login() (Colab) or `hf auth login` first.

Run from the project root:
    python -m scripts.push_to_hub --model-dir /content/drive/MyDrive/newsdesk-de/model-512
"""

import argparse

from huggingface_hub import HfApi

DEFAULT_REPO = "samuelHoferDev/newsdesk-de"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="folder written by trainer.save_model")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--card", default="MODEL_CARD.md", help="becomes the README.md of the Hub repo")
    args = parser.parse_args()

    api = HfApi()

    # Create the model repository on the Hub; does nothing if it already exists
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True)

    # Weights, config and tokenizer. training_args.bin is a pickle file: it can run code when
    # loaded, the Hub warns about it, and nobody needs it to use the model.
    api.upload_folder(
        folder_path=args.model_dir,
        repo_id=args.repo_id,
        ignore_patterns=["training_args.bin"],
        commit_message="Upload fine-tuned model (max length 512)",
    )

    # The model card becomes the repository's README
    api.upload_file(
        path_or_fileobj=args.card,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        commit_message="Add model card",
    )

    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()