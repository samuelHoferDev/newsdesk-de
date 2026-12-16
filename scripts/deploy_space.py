"""Create or update the Gradio demo on Hugging Face Spaces.

Uploads app.py plus the Space's README.md and requirements.txt from the space/ folder.
Needs a write token: run `hf auth login` once first.

Run from the project root:  python -m scripts.deploy_space
"""

import argparse

from huggingface_hub import HfApi

DEFAULT_SPACE = "samuelHoferDev/newsdesk-de"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space-id", default=DEFAULT_SPACE)
    args = parser.parse_args()

    api = HfApi()

    # A Space is its own repository type; same name as the model is fine
    api.create_repo(args.space_id, repo_type="space", space_sdk="gradio", exist_ok=True)

    # README.md (settings) and requirements.txt
    api.upload_folder(folder_path="space", repo_id=args.space_id, repo_type="space",
                      commit_message="Space settings and requirements")

    # The app itself
    api.upload_file(path_or_fileobj="app.py", path_in_repo="app.py", repo_id=args.space_id,
                    repo_type="space", commit_message="Update app")

    print(f"Done: https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()