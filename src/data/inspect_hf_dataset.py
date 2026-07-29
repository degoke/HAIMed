import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", required=True)

    return parser.parse_args()


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [make_json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    if value is None:
        return None

    return str(value)


def main() -> None:
    args = parse_arguments()

    print("Downloading dataset metadata and files...")

    dataset = load_dataset(
        args.repo_id,
        args.config,
        revision=args.revision,
    )

    report = {
        "repository": args.repo_id,
        "revision": args.revision,
        "configuration": args.config,
        "splits": {},
    }

    for split_name, split in dataset.items():
        print(f"\nSplit: {split_name}")
        print(f"Rows: {len(split)}")
        print(f"Fingerprint: {split._fingerprint}")
        print(f"Features: {split.features}")

        first_example = (
            make_json_safe(split[0])
            if len(split) > 0
            else None
        )

        report["splits"][split_name] = {
            "rows": len(split),
            "fingerprint": split._fingerprint,
            "features": str(split.features),
            "first_example": first_example,
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nInspection saved to: {output_path}")


if __name__ == "__main__":
    main()
