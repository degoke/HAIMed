import argparse

from huggingface_hub import HfApi


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve a Hugging Face dataset revision "
            "to an immutable commit SHA."
        )
    )

    parser.add_argument(
        "--repo-id",
        required=True,
        help="For example: openlifescienceai/medmcqa",
    )

    parser.add_argument(
        "--revision",
        default="main",
        help="Branch, tag or commit. Default: main",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    api = HfApi()

    info = api.dataset_info(
        repo_id=args.repo_id,
        revision=args.revision,
    )

    print(f"Repository: {args.repo_id}")
    print(f"Requested revision: {args.revision}")
    print(f"Resolved commit: {info.sha}")


if __name__ == "__main__":
    main()
