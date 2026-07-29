import argparse
import json
from collections import defaultdict
from pathlib import Path


ALLOWED_TEMPLATES = {
    "train": {
        "train-basic.html",
        "train-diagnostic-centre.html",
    },
    "validation": {
        "validation-compact.html",
    },
    "test": {
        "test-dense.html",
    },
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--render-manifest",
        required=True,
    )

    parser.add_argument(
        "--degradation-manifest",
        required=False,
    )

    return parser.parse_args()


def read_json(path: Path) -> dict:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main() -> None:
    args = parse_arguments()

    render_manifest = read_json(
        Path(args.render_manifest)
    )

    patient_splits = defaultdict(set)
    report_splits = defaultdict(set)
    errors = []

    for item in render_manifest["documents"]:
        split = item["split"]
        patient_id = item["patient_id"]
        report_id = item["report_id"]
        template_id = item["template_id"]

        patient_splits[patient_id].add(split)
        report_splits[report_id].add(split)

        if template_id not in ALLOWED_TEMPLATES[
            split
        ]:
            errors.append(
                {
                    "reason": "template_leakage",
                    "report_id": report_id,
                    "split": split,
                    "template_id": template_id,
                }
            )

        for field in [
            "canonical_path",
            "html_path",
            "pdf_path",
            "clean_image_path",
        ]:
            if not Path(item[field]).exists():
                errors.append(
                    {
                        "reason": "missing_file",
                        "report_id": report_id,
                        "field": field,
                        "path": item[field],
                    }
                )

    for patient_id, splits in patient_splits.items():
        if len(splits) > 1:
            errors.append(
                {
                    "reason": (
                        "patient_split_leakage"
                    ),
                    "patient_id": patient_id,
                    "splits": sorted(splits),
                }
            )

    for report_id, splits in report_splits.items():
        if len(splits) > 1:
            errors.append(
                {
                    "reason": (
                        "report_split_leakage"
                    ),
                    "report_id": report_id,
                    "splits": sorted(splits),
                }
            )

    if args.degradation_manifest:
        degradation_manifest = read_json(
            Path(args.degradation_manifest)
        )

        rendered_reports = {
            item["report_id"]: item
            for item
            in render_manifest["documents"]
        }

        for item in degradation_manifest["images"]:
            report_id = item["report_id"]
            source = rendered_reports.get(report_id)

            if source is None:
                errors.append(
                    {
                        "reason": (
                            "degradation_without_source"
                        ),
                        "report_id": report_id,
                    }
                )
                continue

            if item["split"] != source["split"]:
                errors.append(
                    {
                        "reason": (
                            "degradation_split_mismatch"
                        ),
                        "report_id": report_id,
                    }
                )

            if (
                item["canonical_path"]
                != source["canonical_path"]
            ):
                errors.append(
                    {
                        "reason": (
                            "ground_truth_mismatch"
                        ),
                        "report_id": report_id,
                    }
                )

            if not Path(
                item["degraded_image_path"]
            ).exists():
                errors.append(
                    {
                        "reason": (
                            "missing_degraded_image"
                        ),
                        "report_id": report_id,
                    }
                )

    print(
        f"Patients checked: "
        f"{len(patient_splits)}"
    )
    print(
        f"Reports checked: "
        f"{len(report_splits)}"
    )
    print(f"Integrity errors: {len(errors)}")

    for error in errors[:20]:
        print(json.dumps(error))

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
