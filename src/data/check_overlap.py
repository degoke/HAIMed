import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    return parser.parse_args()


def read_jsonl(path: str) -> list[dict[str, Any]]:
    records = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            records.append(json.loads(line))

    return records


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def user_content(example: dict[str, Any]) -> str:
    for message in example["messages"]:
        if message["role"] == "user":
            return message["content"]

    raise ValueError(
        f"No user message: {example['example_id']}"
    )


def text_hash(example: dict[str, Any]) -> str:
    normalized = normalize_text(
        user_content(example)
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def map_hashes(
    records: list[dict[str, Any]],
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}

    for record in records:
        digest = text_hash(record)

        result.setdefault(digest, []).append(
            record["example_id"]
        )

    return result


def compare(
    first_name: str,
    first: dict[str, list[str]],
    second_name: str,
    second: dict[str, list[str]],
) -> None:
    overlaps = set(first) & set(second)

    print(
        f"{first_name} vs {second_name}: "
        f"{len(overlaps)} exact text overlaps"
    )

    for digest in list(overlaps)[:10]:
        print(f"  {first[digest]} ↔ {second[digest]}")


def main() -> None:
    args = parse_arguments()

    train = map_hashes(read_jsonl(args.train))
    validation = map_hashes(
        read_jsonl(args.validation)
    )
    test = map_hashes(read_jsonl(args.test))

    compare("train", train, "validation", validation)
    compare("train", train, "test", test)
    compare(
        "validation",
        validation,
        "test",
        test,
    )


if __name__ == "__main__":
    main()
