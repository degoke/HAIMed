import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--snapshot-report", required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    output_path = Path(args.output)

    if output_path.exists():
        raise FileExistsError(
            f"Raw snapshot already exists: {output_path}. "
            "Raw data must not be overwritten."
        )

    dataset = load_dataset(
        args.repo_id,
        args.config,
        revision=args.revision,
    )

    dataset.save_to_disk(str(output_path))

    snapshot = {
        "repository": args.repo_id,
        "configuration": args.config,
        "revision": args.revision,
        "downloaded_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "output_path": str(output_path),
        "splits": {
            name: {
                "rows": len(split),
                "fingerprint": split._fingerprint,
            }
            for name, split in dataset.items()
        },
    }

    report_path = Path(args.snapshot_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(snapshot, file, indent=2)

    print(f"Dataset saved to: {output_path}")
    print(f"Snapshot report saved to: {report_path}")


if __name__ == "__main__":
    main()
