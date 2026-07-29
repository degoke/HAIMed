import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi

from src.data.ct_rate.load_config import load_config


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    return parser.parse_args()


def categorize(path: str) -> str:
    lower = path.lower()

    if lower.endswith((".nii", ".nii.gz")):
        return "nifti"

    if lower.endswith(".csv"):
        return "csv"

    if lower.endswith(".json"):
        return "json"

    if lower.endswith(
        (".txt", ".md", ".yaml", ".yml")
    ):
        return "text"

    return "other"


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)

    repository = config["dataset"]["repository"]
    revision = config["dataset"]["revision"]

    api = HfApi()

    files = api.list_repo_files(
        repo_id=repository,
        repo_type="dataset",
        revision=revision,
    )

    records = [
        {
            "path": path,
            "category": categorize(path),
        }
        for path in sorted(files)
    ]

    category_counts: dict[str, int] = {}

    for record in records:
        category = record["category"]

        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    report = {
        "repository": repository,
        "revision": revision,
        "listed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_files": len(records),
        "category_counts": category_counts,
        "files": records,
    }

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print(f"Repository: {repository}")
    print(f"Revision: {revision}")
    print(f"Total files: {len(records)}")
    print()

    for category, count in sorted(
        category_counts.items()
    ):
        print(f"{category}: {count}")

    print()
    print("CSV files:")

    for record in records:
        if record["category"] == "csv":
            print(f"  {record['path']}")

    print()
    print(f"Saved inventory to: {output_path}")


if __name__ == "__main__":
    main()
