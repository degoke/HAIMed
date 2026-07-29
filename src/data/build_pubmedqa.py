import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_from_disk
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from src.data.schemas import CanonicalTextExample


ALLOWED_LABELS = {"yes", "no", "maybe"}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--seed", type=int, default=20260725)

    return parser.parse_args()


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_evidence(context: dict[str, Any]) -> str:
    raw_contexts = context.get("contexts", [])

    paragraphs = [
        clean_text(paragraph)
        for paragraph in raw_contexts
        if clean_text(paragraph)
    ]

    if not paragraphs:
        raise ValueError("No usable evidence paragraphs")

    return "\n".join(
        f"[{index}] {paragraph}"
        for index, paragraph in enumerate(
            paragraphs,
            start=1,
        )
    )


def convert_row(
    row: dict[str, Any],
    source_split: str,
    revision: str,
) -> CanonicalTextExample:
    source_id = clean_text(row.get("pubid"))
    question = clean_text(row.get("question"))
    label = clean_text(
        row.get("final_decision")
    ).lower()

    if not source_id:
        raise ValueError("Missing PubMed ID")

    if not question:
        raise ValueError("Question is empty")

    if label not in ALLOWED_LABELS:
        raise ValueError(
            f"Invalid final decision: {label}"
        )

    context = row.get("context")

    if not isinstance(context, dict):
        raise ValueError(
            "Context must be an object"
        )

    evidence = build_evidence(context)

    user_content = (
        "Read the biomedical evidence below and answer "
        "the research question.\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Question:\n{question}\n\n"
        "Return only valid JSON in this exact form:\n"
        '{"answer":"yes|no|maybe"}'
    )

    assistant_output = json.dumps(
        {"answer": label},
        separators=(",", ":"),
    )

    example = {
        "schema_version": "1.0.0",
        "example_id": (
            f"pubmedqa-expert-{source_split}-{source_id}"
        ),
        "task": "evidence_qa",
        "source": {
            "dataset_id": "pubmedqa",
            "source_example_id": source_id,
            "source_split": source_split,
            "source_revision": revision,
        },
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the supplied biomedical "
                    "evidence. Do not add information that is "
                    "not supported by the evidence."
                ),
            },
            {
                "role": "user",
                "content": user_content,
            },
            {
                "role": "assistant",
                "content": assistant_output,
            },
        ],
        "target": {
            "answer": label,
        },
        "metadata": {
            "language": "en",
            "label_origin": "expert_annotation",
            "annotation_quality": "expert",
            "pubmed_id": source_id,
            "long_answer_used_for_training": False,
            "quality_status": "automatically_validated",
        },
        "governance": {
            "licence": "MIT",
            "allowed_for_training": True,
            "allowed_for_redistribution": None,
        },
        "processing": {
            "pipeline_version": "pubmedqa-expert-v1",
            "transformations": [
                "whitespace_normalization",
                "evidence_paragraph_numbering",
                "label_lowercasing",
                "long_answer_excluded",
            ],
        },
    }

    return CanonicalTextExample.model_validate(example)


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


def label_for(row: dict[str, Any]) -> str:
    return clean_text(
        row.get("final_decision")
    ).lower()


def main() -> None:
    args = parse_arguments()

    dataset = load_from_disk(args.input)

    if "train" not in dataset:
        raise ValueError(
            "Expected PubMedQA to contain a train split"
        )

    rows = [
        dict(row)
        for row in dataset["train"]
    ]

    valid_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for row in rows:
        try:
            if label_for(row) not in ALLOWED_LABELS:
                raise ValueError(
                    f"Invalid label: {label_for(row)}"
                )

            build_evidence(row["context"])
            valid_rows.append(row)

        except (KeyError, TypeError, ValueError) as error:
            rejected.append(
                {
                    "source_example_id": clean_text(
                        row.get("pubid")
                    ),
                    "reason": str(error),
                }
            )

    labels = [label_for(row) for row in valid_rows]

    train_rows, remainder_rows = train_test_split(
        valid_rows,
        test_size=0.30,
        random_state=args.seed,
        stratify=labels,
    )

    remainder_labels = [
        label_for(row)
        for row in remainder_rows
    ]

    validation_rows, test_rows = train_test_split(
        remainder_rows,
        test_size=0.50,
        random_state=args.seed,
        stratify=remainder_labels,
    )

    splits = {
        "train": train_rows,
        "validation": validation_rows,
        "test": test_rows,
    }

    output_directory = Path(args.output_directory)

    for split_name, split_rows in splits.items():
        converted: list[dict[str, Any]] = []

        for row in split_rows:
            try:
                example = convert_row(
                    row=row,
                    source_split=split_name,
                    revision=args.revision,
                )

                converted.append(
                    example.model_dump(mode="json")
                )

            except (ValueError, ValidationError) as error:
                rejected.append(
                    {
                        "source_example_id": clean_text(
                            row.get("pubid")
                        ),
                        "reason": str(error),
                    }
                )

        output_path = (
            output_directory / f"{split_name}.jsonl"
        )

        write_jsonl(output_path, converted)

        label_counts: dict[str, int] = {
            label: 0
            for label in sorted(ALLOWED_LABELS)
        }

        for example in converted:
            label = example["target"]["answer"]
            label_counts[label] += 1

        print(f"\n{split_name}: {len(converted)}")

        for label, count in label_counts.items():
            print(f"  {label}: {count}")

    write_jsonl(
        Path(args.rejected),
        rejected,
    )

    print(f"\nRejected: {len(rejected)}")


if __name__ == "__main__":
    main()
