import argparse
import json
import random
from pathlib import Path
from typing import Any


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--medmcqa-train",
        required=True,
    )

    parser.add_argument(
        "--pubmedqa-directory",
        required=True,
    )

    parser.add_argument(
        "--output-directory",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260725,
    )

    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )
            file.write("\n")


def assert_unique_ids(
    records: list[dict[str, Any]],
) -> None:
    seen: set[str] = set()

    for record in records:
        example_id = record["example_id"]

        if example_id in seen:
            raise ValueError(
                f"Duplicate example ID: {example_id}"
            )

        seen.add(example_id)


def main() -> None:
    args = parse_arguments()
    rng = random.Random(args.seed)

    medmcqa_train = read_jsonl(
        Path(args.medmcqa_train)
    )

    pubmedqa_directory = Path(
        args.pubmedqa_directory
    )

    pubmedqa_train = read_jsonl(
        pubmedqa_directory / "train.jsonl"
    )

    validation = read_jsonl(
        pubmedqa_directory / "validation.jsonl"
    )

    test = read_jsonl(
        pubmedqa_directory / "test.jsonl"
    )

    train = medmcqa_train + pubmedqa_train

    assert_unique_ids(train)
    assert_unique_ids(validation)
    assert_unique_ids(test)

    train_ids = {
        example["example_id"]
        for example in train
    }

    validation_ids = {
        example["example_id"]
        for example in validation
    }

    test_ids = {
        example["example_id"]
        for example in test
    }

    if train_ids & validation_ids:
        raise ValueError(
            "Train and validation IDs overlap"
        )

    if train_ids & test_ids:
        raise ValueError(
            "Train and test IDs overlap"
        )

    if validation_ids & test_ids:
        raise ValueError(
            "Validation and test IDs overlap"
        )

    rng.shuffle(train)

    output_directory = Path(
        args.output_directory
    )

    write_jsonl(
        output_directory / "train.jsonl",
        train,
    )

    write_jsonl(
        output_directory / "validation.jsonl",
        validation,
    )

    write_jsonl(
        output_directory / "test.jsonl",
        test,
    )

    report = {
        "dataset_version": "text-v0.1",
        "seed": args.seed,
        "train_examples": len(train),
        "validation_examples": len(validation),
        "test_examples": len(test),
        "train_sources": {
            "medmcqa": len(medmcqa_train),
            "pubmedqa_expert": len(pubmedqa_train),
        },
    }

    with (
        output_directory / "mixture-report.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
