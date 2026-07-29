import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_from_disk
from pydantic import ValidationError

from src.data.schemas import CanonicalTextExample


OPTION_LETTERS = ["A", "B", "C", "D"]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rejected", required=True)
    parser.add_argument("--selection-output", required=True)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260725)

    return parser.parse_args()


def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_source_id(row: dict[str, Any], row_index: int) -> str:
    original_id = row.get("id")

    if original_id is not None and str(original_id).strip():
        return str(original_id).strip()

    stable_content = json.dumps(
        {
            "question": row.get("question"),
            "opa": row.get("opa"),
            "opb": row.get("opb"),
            "opc": row.get("opc"),
            "opd": row.get("opd"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )

    digest = hashlib.sha256(
        stable_content.encode("utf-8")
    ).hexdigest()[:16]

    return f"row-{row_index}-{digest}"


def map_zero_based_answer(raw_answer: Any) -> str:
    try:
        index = int(raw_answer)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Answer is not an integer: {raw_answer}"
        ) from error

    if index not in {0, 1, 2, 3}:
        raise ValueError(
            f"Expected answer index 0, 1, 2 or 3; got {index}"
        )

    return OPTION_LETTERS[index]


def format_question(
    question: str,
    options: list[str],
) -> str:
    option_lines = "\n".join(
        f"{letter}. {option}"
        for letter, option in zip(
            OPTION_LETTERS,
            options,
        )
    )

    return (
        f"Question: {question}\n\n"
        f"Options:\n{option_lines}\n\n"
        "Return only valid JSON in this exact form:\n"
        '{"answer":"A|B|C|D"}'
    )


def validate_raw_row(row: dict[str, Any]) -> None:
    question = clean_text(row.get("question"))

    options = [
        clean_text(row.get("opa")),
        clean_text(row.get("opb")),
        clean_text(row.get("opc")),
        clean_text(row.get("opd")),
    ]

    if not question:
        raise ValueError("Question is empty")

    if any(not option for option in options):
        raise ValueError("One or more options are empty")

    normalized_options = {
        option.casefold()
        for option in options
    }

    if len(normalized_options) != 4:
        raise ValueError("Options are not unique")

    map_zero_based_answer(row.get("cop"))


def convert_row(
    row: dict[str, Any],
    row_index: int,
    revision: str,
) -> CanonicalTextExample:
    validate_raw_row(row)

    source_id = make_source_id(row, row_index)
    answer = map_zero_based_answer(row["cop"])

    question = clean_text(row["question"])

    options = [
        clean_text(row["opa"]),
        clean_text(row["opb"]),
        clean_text(row["opc"]),
        clean_text(row["opd"]),
    ]

    assistant_output = json.dumps(
        {"answer": answer},
        separators=(",", ":"),
    )

    example = {
        "schema_version": "1.0.0",
        "example_id": f"medmcqa-train-{source_id}",
        "task": "medical_mcq",
        "source": {
            "dataset_id": "medmcqa",
            "source_example_id": source_id,
            "source_split": "train",
            "source_revision": revision,
        },
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the medical multiple-choice question. "
                    "Return only valid JSON and do not add an explanation."
                ),
            },
            {
                "role": "user",
                "content": format_question(
                    question,
                    options,
                ),
            },
            {
                "role": "assistant",
                "content": assistant_output,
            },
        ],
        "target": {
            "answer": answer,
        },
        "metadata": {
            "subject": clean_text(
                row.get("subject_name")
            ) or None,
            "topic": clean_text(
                row.get("topic_name")
            ) or None,
            "choice_type": clean_text(
                row.get("choice_type")
            ) or None,
            "language": "en",
            "label_origin": "dataset_ground_truth",
            "contains_explanation": False,
            "source_explanation_available": bool(
                clean_text(row.get("exp"))
            ),
            "quality_status": "automatically_validated",
        },
        "governance": {
            "licence": "MIT",
            "allowed_for_training": True,
            "allowed_for_redistribution": None,
        },
        "processing": {
            "pipeline_version": "medmcqa-v1",
            "transformations": [
                "whitespace_normalization",
                "option_formatting",
                "zero_based_answer_index_to_letter",
                "source_explanation_excluded",
            ],
        },
    }

    return CanonicalTextExample.model_validate(example)


def group_rows_by_subject(
    rows: list[dict[str, Any]],
) -> dict[str, list[tuple[int, dict[str, Any]]]]:
    groups: dict[
        str,
        list[tuple[int, dict[str, Any]]],
    ] = {}

    for index, row in enumerate(rows):
        subject = clean_text(
            row.get("subject_name")
        ) or "unknown"

        groups.setdefault(subject, []).append(
            (index, row)
        )

    return groups


def select_stratified_rows(
    rows: list[dict[str, Any]],
    count: int,
    seed: int,
) -> list[tuple[int, dict[str, Any]]]:
    rng = random.Random(seed)

    groups = group_rows_by_subject(rows)
    total_rows = len(rows)

    selected: list[tuple[int, dict[str, Any]]] = []
    selected_indices: set[int] = set()

    for subject, group in sorted(groups.items()):
        proportion = len(group) / total_rows
        group_count = round(count * proportion)
        group_count = max(1, group_count)
        group_count = min(group_count, len(group))

        chosen = rng.sample(group, group_count)

        for index, row in chosen:
            if index not in selected_indices:
                selected.append((index, row))
                selected_indices.add(index)

    if len(selected) > count:
        selected = rng.sample(selected, count)
        selected_indices = {
            index for index, _ in selected
        }

    if len(selected) < count:
        remaining = [
            (index, row)
            for index, row in enumerate(rows)
            if index not in selected_indices
        ]

        additional = rng.sample(
            remaining,
            count - len(selected),
        )

        selected.extend(additional)

    rng.shuffle(selected)
    return selected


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


def main() -> None:
    args = parse_arguments()

    dataset = load_from_disk(args.input)

    if "train" not in dataset:
        raise ValueError(
            "The downloaded dataset has no train split"
        )

    raw_rows = [
        dict(row)
        for row in dataset["train"]
    ]

    selected = select_stratified_rows(
        raw_rows,
        count=args.count,
        seed=args.seed,
    )

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    selection_records: list[dict[str, Any]] = []

    for row_index, row in selected:
        source_id = make_source_id(row, row_index)

        selection_records.append(
            {
                "row_index": row_index,
                "source_example_id": source_id,
            }
        )

        try:
            example = convert_row(
                row=row,
                row_index=row_index,
                revision=args.revision,
            )

            accepted.append(
                example.model_dump(mode="json")
            )

        except (ValueError, ValidationError) as error:
            rejected.append(
                {
                    "row_index": row_index,
                    "source_example_id": source_id,
                    "reason": str(error),
                }
            )

    write_jsonl(
        Path(args.output),
        accepted,
    )

    write_jsonl(
        Path(args.rejected),
        rejected,
    )

    selection_path = Path(args.selection_output)
    selection_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    selection_report = {
        "dataset_id": "medmcqa",
        "revision": args.revision,
        "seed": args.seed,
        "requested_count": args.count,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "selected_rows": selection_records,
    }

    with selection_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            selection_report,
            file,
            indent=2,
        )

    subjects = Counter(
        example["metadata"]["subject"]
        for example in accepted
    )

    print(f"Accepted examples: {len(accepted)}")
    print(f"Rejected examples: {len(rejected)}")
    print("Most common subjects:")
    if len(accepted) != args.count:
        print(
            f"Requested {args.count} examples, "
            f"but only {len(accepted)} passed validation. "
            "Inspect the rejection file and improve the "
            "sampling or validation process."
        )

    for subject, subject_count in subjects.most_common(10):
        print(f"  {subject}: {subject_count}")

    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
