import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ct_rate.load_config import load_config


CONDITIONS = (
    "pleural_effusion",
    "lung_nodule",
    "cardiomegaly",
)

SPLIT_ORDER = (
    "train",
    "validation",
    "test",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select one reconstruction per study and assign "
            "patients to reproducible train, validation and test "
            "splits with exact study counts."
        )
    )

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--catalogue",
        required=True,
    )

    parser.add_argument(
        "--labels",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--summary-output",
        required=True,
    )

    parser.add_argument(
        "--attempts",
        type=int,
        default=5000,
    )

    return parser.parse_args()


def select_reconstruction(
    group: pd.DataFrame,
    preferred_id: int,
) -> pd.Series:
    preferred = group[
        group["reconstruction_id"]
        == preferred_id
    ]

    if not preferred.empty:
        return preferred.sort_values(
            "repository_path"
        ).iloc[0]

    return group.sort_values(
        [
            "reconstruction_id",
            "repository_path",
        ]
    ).iloc[0]


def choose_one_volume_per_study(
    catalogue: pd.DataFrame,
    preferred_id: int,
) -> pd.DataFrame:
    rows = []

    for _, group in catalogue.groupby(
        "study_id",
        sort=True,
    ):
        rows.append(
            select_reconstruction(
                group,
                preferred_id=preferred_id,
            )
        )

    selected = pd.DataFrame(rows)

    return selected.reset_index(drop=True)


def create_patient_table(
    studies: pd.DataFrame,
) -> pd.DataFrame:
    aggregation = {
        "study_id": "count",
    }

    for condition in CONDITIONS:
        aggregation[condition] = "sum"

    patients = (
        studies.groupby("patient_id")
        .agg(aggregation)
        .rename(
            columns={
                "study_id": "study_count",
                **{
                    condition: (
                        f"{condition}_positive_studies"
                    )
                    for condition in CONDITIONS
                },
            }
        )
        .reset_index()
    )

    return patients


def assignment_score(
    assigned: dict[str, list[str]],
    patients_by_id: dict[str, dict],
    targets: dict[str, int],
    global_rates: dict[str, float],
) -> float:
    score = 0.0

    for split in SPLIT_ORDER:
        patient_ids = assigned[split]

        study_count = sum(
            patients_by_id[patient_id][
                "study_count"
            ]
            for patient_id in patient_ids
        )

        if study_count != targets[split]:
            return float("inf")

        for condition in CONDITIONS:
            positive_count = sum(
                patients_by_id[patient_id][
                    f"{condition}_positive_studies"
                ]
                for patient_id in patient_ids
            )

            split_rate = (
                positive_count / study_count
                if study_count
                else 0.0
            )

            score += abs(
                split_rate - global_rates[condition]
            )

    return score


def try_assignment(
    patients: pd.DataFrame,
    targets: dict[str, int],
    rng: random.Random,
) -> dict[str, list[str]] | None:
    records = patients.to_dict(
        orient="records"
    )

    # Larger patient groups are placed first because they are
    # harder to fit into the remaining exact capacities.
    rng.shuffle(records)
    records.sort(
        key=lambda item: item["study_count"],
        reverse=True,
    )

    assigned = {
        split: []
        for split in SPLIT_ORDER
    }

    remaining = dict(targets)

    for patient in records:
        count = int(patient["study_count"])

        possible = [
            split
            for split in SPLIT_ORDER
            if remaining[split] >= count
        ]

        if not possible:
            continue

        # Prefer the split with the greatest proportional
        # remaining capacity. Random noise resolves ties
        # reproducibly within each attempt.
        split = max(
            possible,
            key=lambda candidate: (
                remaining[candidate]
                / targets[candidate],
                rng.random(),
            ),
        )

        assigned[split].append(
            patient["patient_id"]
        )
        remaining[split] -= count

        if all(
            remaining[name] == 0
            for name in SPLIT_ORDER
        ):
            return assigned

    return None


def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)

    selection_config = config["selection"]

    seed = int(selection_config["seed"])

    targets = {
        split: int(
            selection_config[
                "target_studies"
            ][split]
        )
        for split in SPLIT_ORDER
    }

    preferred_id = int(
        selection_config[
            "reconstruction"
        ]["preferred_id"]
    )

    catalogue = pd.read_csv(
        args.catalogue
    )

    labels = pd.read_csv(
        args.labels
    )

    required_catalogue_columns = {
        "patient_id",
        "study_id",
        "volume_id",
        "reconstruction_id",
        "repository_path",
    }

    missing_catalogue_columns = (
        required_catalogue_columns
        - set(catalogue.columns)
    )

    if missing_catalogue_columns:
        raise KeyError(
            "Catalogue is missing columns: "
            f"{sorted(missing_catalogue_columns)}"
        )

    required_label_columns = {
        "patient_id",
        "study_id",
        *CONDITIONS,
    }

    missing_label_columns = (
        required_label_columns
        - set(labels.columns)
    )

    if missing_label_columns:
        raise KeyError(
            "Labels are missing columns: "
            f"{sorted(missing_label_columns)}"
        )

    selected_volumes = (
        choose_one_volume_per_study(
            catalogue,
            preferred_id=preferred_id,
        )
    )

    studies = labels.merge(
        selected_volumes[
            [
                "patient_id",
                "study_id",
                "volume_id",
                "reconstruction_id",
                "repository_path",
                "source_partition",
            ]
        ],
        on=[
            "patient_id",
            "study_id",
        ],
        how="inner",
        validate="one_to_one",
    )

    if len(studies) < sum(targets.values()):
        raise RuntimeError(
            "Not enough labelled studies with available volumes. "
            f"Required {sum(targets.values()):,}; "
            f"found {len(studies):,}."
        )

    patients = create_patient_table(
        studies
    )

    patients_by_id = {
        row["patient_id"]: row
        for row in patients.to_dict(
            orient="records"
        )
    }

    global_rates = {
        condition: float(
            studies[condition].mean()
        )
        for condition in CONDITIONS
    }

    best_assignment = None
    best_score = float("inf")
    successful_attempts = 0

    for attempt in range(args.attempts):
        rng = random.Random(
            seed + attempt
        )

        assignment = try_assignment(
            patients=patients,
            targets=targets,
            rng=rng,
        )

        if assignment is None:
            continue

        successful_attempts += 1

        score = assignment_score(
            assigned=assignment,
            patients_by_id=patients_by_id,
            targets=targets,
            global_rates=global_rates,
        )

        if score < best_score:
            best_score = score
            best_assignment = assignment

    if best_assignment is None:
        raise RuntimeError(
            "Could not find an exact patient-grouped split after "
            f"{args.attempts:,} attempts. Inspect the distribution "
            "of studies per patient. You may need a more exact "
            "optimization algorithm, but must not split patients."
        )

    patient_to_split = {}

    for split, patient_ids in (
        best_assignment.items()
    ):
        for patient_id in patient_ids:
            if patient_id in patient_to_split:
                raise ValueError(
                    f"Patient assigned twice: {patient_id}"
                )

            patient_to_split[patient_id] = split

    selected = studies[
        studies["patient_id"].isin(
            patient_to_split
        )
    ].copy()

    selected["split"] = selected[
        "patient_id"
    ].map(patient_to_split)

    split_rank = {
        split: index
        for index, split in enumerate(
            SPLIT_ORDER
        )
    }

    selected["_split_rank"] = selected[
        "split"
    ].map(split_rank)

    selected = (
        selected.sort_values(
            [
                "_split_rank",
                "patient_id",
                "study_id",
            ]
        )
        .drop(columns=["_split_rank"])
        .reset_index(drop=True)
    )

    actual_counts = (
        selected["split"]
        .value_counts()
        .to_dict()
    )

    for split, target in targets.items():
        actual = int(
            actual_counts.get(split, 0)
        )

        if actual != target:
            raise ValueError(
                f"{split} contains {actual} studies; "
                f"expected {target}."
            )

    # Confirm each patient appears in exactly one split.
    patient_split_counts = (
        selected.groupby("patient_id")[
            "split"
        ].nunique()
    )

    leaking_patients = patient_split_counts[
        patient_split_counts > 1
    ]

    if not leaking_patients.empty:
        raise ValueError(
            "Patients appear in multiple splits: "
            f"{leaking_patients.index.tolist()[:20]}"
        )

    # Confirm one study and volume per selected row.
    if selected["study_id"].duplicated().any():
        raise ValueError(
            "Duplicate study IDs in selection."
        )

    if selected["volume_id"].duplicated().any():
        raise ValueError(
            "Duplicate volume IDs in selection."
        )

    output_columns = [
        "split",
        "patient_id",
        "study_id",
        "volume_id",
        "reconstruction_id",
        "repository_path",
        *CONDITIONS,
        "source_partition",
        "source_file_role",
        "source_identifier",
    ]

    selected = selected[output_columns]

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected.to_csv(
        output_path,
        index=False,
        lineterminator="\n",
    )

    split_summary = {}

    for split in SPLIT_ORDER:
        subset = selected[
            selected["split"] == split
        ]

        split_summary[split] = {
            "studies": int(len(subset)),
            "patients": int(
                subset["patient_id"].nunique()
            ),
            "conditions": {
                condition: {
                    "positive": int(
                        subset[condition].sum()
                    ),
                    "negative": int(
                        len(subset)
                        - subset[condition].sum()
                    ),
                    "positive_rate": float(
                        subset[condition].mean()
                    ),
                }
                for condition in CONDITIONS
            },
        }

    csv_bytes = output_path.read_bytes()
    selection_sha256 = hashlib.sha256(
        csv_bytes
    ).hexdigest()

    summary = {
        "dataset_id": "ct_rate",
        "seed": seed,
        "attempts_requested": args.attempts,
        "successful_attempts": (
            successful_attempts
        ),
        "balance_score": best_score,
        "grouping_unit": "patient",
        "reconstruction_policy": {
            "preferred_id": preferred_id,
            "fallback": "lowest_numeric_id",
        },
        "selection_sha256": selection_sha256,
        "splits": split_summary,
    }

    summary_path = Path(
        args.summary_output
    )
    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("Study selection completed.")
    print()
    print(
        f"Successful candidate assignments: "
        f"{successful_attempts:,}"
    )
    print(f"Balance score: {best_score:.8f}")
    print()

    for split in SPLIT_ORDER:
        details = split_summary[split]

        print(
            f"{split}: "
            f"{details['studies']} studies, "
            f"{details['patients']} patients"
        )

        for condition in CONDITIONS:
            condition_details = (
                details["conditions"][condition]
            )

            print(
                f"  {condition}: "
                f"{condition_details['positive']} positive, "
                f"{condition_details['negative']} negative, "
                f"rate="
                f"{condition_details['positive_rate']:.4f}"
            )

    print()
    print(f"Selection SHA-256: {selection_sha256}")
    print(f"Selected studies: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
