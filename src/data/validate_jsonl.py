import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from src.data.schemas import CanonicalTextExample


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    path = Path(args.input)

    if not path.exists():
        raise FileNotFoundError(path)

    seen_ids: set[str] = set()
    task_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    errors: list[dict] = []
    total = 0

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            total += 1

            try:
                raw = json.loads(line)
                example = (
                    CanonicalTextExample.model_validate(raw)
                )

                if example.example_id in seen_ids:
                    raise ValueError(
                        f"Duplicate example_id: "
                        f"{example.example_id}"
                    )

                seen_ids.add(example.example_id)
                task_counts[example.task] += 1
                source_counts[
                    example.source.dataset_id
                ] += 1

                assistant_output = json.loads(
                    example.messages[-1].content
                )

                if assistant_output != example.target:
                    raise ValueError(
                        "Assistant output and target differ"
                    )

            except (
                json.JSONDecodeError,
                ValidationError,
                ValueError,
            ) as error:
                errors.append(
                    {
                        "line_number": line_number,
                        "error": str(error),
                    }
                )

    print(f"File: {path}")
    print(f"Total lines: {total}")
    print(f"Valid IDs: {len(seen_ids)}")
    print(f"Errors: {len(errors)}")
    print(f"Tasks: {dict(task_counts)}")
    print(f"Sources: {dict(source_counts)}")

    if errors:
        print("\nFirst ten errors:")

        for error in errors[:10]:
            print(error)

        raise SystemExit(1)

    print("Validation passed.")


if __name__ == "__main__":
    main()
