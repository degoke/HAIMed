import argparse
import json
import random
from pathlib import Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260725)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    with Path(args.input).open(
        "r",
        encoding="utf-8",
    ) as file:
        records = [
            json.loads(line)
            for line in file
        ]

    if args.count > len(records):
        raise ValueError(
            "Review count is larger than dataset"
        )

    rng = random.Random(args.seed)
    sample = rng.sample(records, args.count)

    review_records = []

    for example in sample:
        review_records.append(
            {
                "example_id": example["example_id"],
                "task": example["task"],
                "source": example["source"],
                "messages": example["messages"],
                "target": example["target"],
                "review": {
                    "question_clear": None,
                    "options_valid": None,
                    "answer_supported": None,
                    "format_correct": None,
                    "safe_for_training": None,
                    "notes": None,
                },
            }
        )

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
            review_records,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Saved {len(review_records)} "
        f"examples to {output_path}"
    )


if __name__ == "__main__":
    main()
