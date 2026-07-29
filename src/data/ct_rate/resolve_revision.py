import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve and record the exact commit revision "
            "of a Hugging Face dataset repository."
        )
    )

    parser.add_argument(
        "--repo-id",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    api = HfApi()

    information = api.dataset_info(
        repo_id=args.repo_id,
    )

    if not information.sha:
        raise RuntimeError(
            "Hugging Face did not return a repository SHA."
        )

    snapshot = {
        "dataset_id": "ct_rate",
        "repository": args.repo_id,
        "resolved_revision": information.sha,
        "resolved_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "gated": information.gated,
        "private": information.private,
    }

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        raise FileExistsError(
            f"Snapshot record already exists: {output_path}. "
            "Do not overwrite an existing source snapshot."
        )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            snapshot,
            file,
            indent=2,
        )

    print(
        json.dumps(
            snapshot,
            indent=2,
        )
    )

    print()
    print(f"Saved snapshot record to: {output_path}")


if __name__ == "__main__":
    main()
