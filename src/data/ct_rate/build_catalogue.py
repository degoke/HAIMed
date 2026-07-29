import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.ct_rate.identifiers import (
    parse_volume_id,
)
from src.data.ct_rate.load_config import load_config


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a patient/study/reconstruction catalogue "
            "from the pinned CT-RATE repository inventory."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--inventory",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--rejected-output",
        required=True,
    )

    return parser.parse_args()


def is_nifti_path(path: str) -> bool:
    lower = path.casefold()

    return lower.endswith(
        (".nii", ".nii.gz")
    )

def identify_source_partition(
    repository_path: str,
    volume_roots: dict[str, str],
) -> str | None:
    """
    Return the configured partition whose repository root contains
    this NIfTI file.

    Exact root matching prevents paths such as:

        dataset/ts_seg/.../train_fixed/...

    from being accepted merely because they contain the text
    'train_fixed'.
    """
    normalized_path = repository_path.strip("/")

    matches = []

    for partition, root in volume_roots.items():
        normalized_root = str(root).strip("/")

        if normalized_path.startswith(
            normalized_root + "/"
        ):
            matches.append(partition)

    if len(matches) > 1:
        raise ValueError(
            f"Repository path matches multiple configured "
            f"volume roots: {repository_path!r}; "
            f"matches={matches}"
        )

    if not matches:
        return None

    return matches[0]


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)

    configured_sources = config.get(
        "volume_sources"
    )

    if not isinstance(configured_sources, dict):
        raise ValueError(
            "Configuration is missing the top-level "
            "volume_sources section."
        )

    required_partitions = {
        "train",
        "valid",
    }

    missing_partitions = (
        required_partitions
        - set(configured_sources)
    )

    if missing_partitions:
        raise ValueError(
            "volume_sources is missing partitions: "
            f"{sorted(missing_partitions)}"
        )

    volume_roots = {}

    for partition in sorted(required_partitions):
        partition_config = configured_sources[
            partition
        ]

        if not isinstance(partition_config, dict):
            raise ValueError(
                f"volume_sources.{partition} "
                "must be a YAML object."
            )

        repository_root = partition_config.get(
            "repository_root"
        )

        if not repository_root:
            raise ValueError(
                f"volume_sources.{partition}."
                "repository_root is missing."
            )

        volume_roots[partition] = (
            str(repository_root).strip("/")
        )

    if len(set(volume_roots.values())) != len(
        volume_roots
    ):
        raise ValueError(
            "Each source partition must use a different "
            "repository root."
        )

    with Path(args.inventory).open(
        "r",
        encoding="utf-8",
    ) as file:
        inventory = json.load(file)

    expected_repository = (
        config["dataset"]["repository"]
    )
    expected_revision = (
        config["dataset"]["revision"]
    )

    if inventory["repository"] != expected_repository:
        raise ValueError(
            "Inventory repository does not match config: "
            f"{inventory['repository']!r} != "
            f"{expected_repository!r}"
        )

    if inventory["revision"] != expected_revision:
        raise ValueError(
            "Inventory revision does not match config: "
            f"{inventory['revision']!r} != "
            f"{expected_revision!r}"
        )

    records: list[dict] = []
    rejected: list[dict] = []

    total_nifti_paths = 0
    ignored_nifti_paths = 0

    accepted_by_partition = {
        partition: 0
        for partition in volume_roots
    }

    for item in inventory["files"]:
        repository_path = item["path"]

        if not is_nifti_path(repository_path):
            continue

        total_nifti_paths += 1

        source_partition = (
            identify_source_partition(
                repository_path=repository_path,
                volume_roots=volume_roots,
            )
        )

        if source_partition is None:
            ignored_nifti_paths += 1
            continue

        accepted_by_partition[
            source_partition
        ] += 1

        try:
            parsed = parse_volume_id(
                repository_path
            )

            identifier_partition = (
                parsed.patient_id.split(
                    "_",
                    maxsplit=1,
                )[0]
            )

            if identifier_partition != source_partition:
                raise ValueError(
                    "Repository directory partition does not "
                    "match the volume identifier: "
                    f"path={repository_path!r}, "
                    f"directory_partition="
                    f"{source_partition!r}, "
                    f"identifier_partition="
                    f"{identifier_partition!r}"
                )

        except ValueError as error:
            rejected.append(
                {
                    "repository_path": repository_path,
                    "reason": str(error),
                }
            )
            continue

        records.append(
            {
                "patient_id": parsed.patient_id,
                "study_id": parsed.study_id,
                "volume_id": parsed.volume_id,
                "reconstruction_id": (
                    parsed.reconstruction_id
                ),
                "repository_path": repository_path,
                "source_partition": source_partition,
            }
        )

    if not records:
        raise RuntimeError(
            "No parseable NIfTI files were found. "
            "Inspect the repository inventory before proceeding."
        )

    frame = pd.DataFrame.from_records(records)

    frame = frame.sort_values(
        [
            "patient_id",
            "study_id",
            "reconstruction_id",
            "repository_path",
        ]
    ).reset_index(drop=True)

    duplicate_paths = frame[
        frame["repository_path"].duplicated(
            keep=False
        )
    ]

    if not duplicate_paths.empty:
        raise ValueError(
            "Duplicate repository paths found:\n"
            + duplicate_paths.head(20).to_string(
                index=False
            )
        )

    duplicate_volume_ids = frame[
        frame["volume_id"].duplicated(
            keep=False
        )
    ]

    if not duplicate_volume_ids.empty:
        raise ValueError(
            "Duplicate volume IDs found:\n"
            + duplicate_volume_ids.head(20).to_string(
                index=False
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame.to_csv(
        output_path,
        index=False,
    )

    rejected_path = Path(
        args.rejected_output
    )
    rejected_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with rejected_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in rejected:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )
            file.write("\n")

    reconstruction_counts = (
        frame.groupby("study_id")
        .size()
        .value_counts()
        .sort_index()
    )

    print("Catalogue created.")
    print()
    print(
        f"All repository NIfTI paths: "
        f"{total_nifti_paths:,}"
    )
    print(
        f"Ignored non-source NIfTI paths: "
        f"{ignored_nifti_paths:,}"
    )
    print(
        f"Accepted source NIfTI paths: "
        f"{len(frame):,}"
    )
    print()

    print("Configured source roots:")

    for partition, root in volume_roots.items():
        print(
            f"  {partition}: {root} "
            f"({accepted_by_partition[partition]:,} files)"
        )

    print()
    print(f"Patients: {frame['patient_id'].nunique():,}")
    print(f"Studies: {frame['study_id'].nunique():,}")
    print(f"Volumes: {frame['volume_id'].nunique():,}")
    print(f"Rejected source paths: {len(rejected):,}")
    print()
    print("Reconstructions per study:")
    print(reconstruction_counts.to_string())
    print()
    print("Source partitions:")
    print(
        frame["source_partition"]
        .value_counts()
        .to_string()
    )
    print()
    print(f"Catalogue: {output_path}")
    print(f"Rejected paths: {rejected_path}")


if __name__ == "__main__":
    main()
