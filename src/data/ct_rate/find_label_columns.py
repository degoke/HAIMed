import argparse
import json
import re
from pathlib import Path


SEARCH_TERMS = {
    "pleural_effusion": [
        "pleural effusion",
        "pleural_effusion",
        "effusion",
    ],
    "lung_nodule": [
        "lung nodule",
        "lung_nodule",
        "pulmonary nodule",
        "pulmonary_nodule",
        "nodule",
    ],
    "cardiomegaly": [
        "cardiomegaly",
        "cardiac enlargement",
        "enlarged heart",
    ],
    "identifier": [
        "volume",
        "volume name",
        "volume_name",
        "name",
        "id",
        "study",
        "scan",
    ],
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--inspection",
        required=True,
    )

    return parser.parse_args()


def normalize(value: str) -> str:
    value = value.casefold()
    value = re.sub(
        r"[^a-z0-9]+",
        " ",
        value,
    )
    value = re.sub(
        r"\s+",
        " ",
        value,
    )
    return value.strip()


def main() -> None:
    args = parse_arguments()

    with Path(args.inspection).open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    matches: dict[str, list[dict]] = {
        key: []
        for key in SEARCH_TERMS
    }

    for item in report["files"]:
        if not item["read_successful"]:
            continue

        for column in item["columns"]:
            normalized_column = normalize(
                column["name"]
            )

            for category, search_terms in (
                SEARCH_TERMS.items()
            ):
                for search_term in search_terms:
                    normalized_term = normalize(
                        search_term
                    )

                    if (
                        normalized_term
                        in normalized_column
                    ):
                        matches[category].append(
                            {
                                "file": item["path"],
                                "column": column["name"],
                                "dtype": column["dtype"],
                                "unique_count": (
                                    column["unique_count"]
                                ),
                                "top_values": (
                                    column["top_values"]
                                ),
                                "matched_term": (
                                    search_term
                                ),
                            }
                        )
                        break

    for category, candidates in matches.items():
        print()
        print("=" * 80)
        print(category.upper())
        print()

        if not candidates:
            print("No candidate columns found.")
            continue

        for candidate in candidates:
            print(
                json.dumps(
                    candidate,
                    indent=2,
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
