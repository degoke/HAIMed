import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.data.ct_rate.load_config import load_config


ALLOWED_SUFFIXES = {
    ".csv",
    ".json",
    ".txt",
    ".md",
    ".yaml",
    ".yml",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    parser.add_argument(
        "--inventory",
        required=True,
    )

    parser.add_argument(
        "--output-directory",
        required=True,
    )

    parser.add_argument(
        "--report",
        required=True,
    )

    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def is_small_metadata_file(path: str) -> bool:
    lower = path.lower()

    if not any(
        lower.endswith(suffix)
        for suffix in ALLOWED_SUFFIXES
    ):
        return False

    relevant_directories = (
        "metadata",
        "multi_abnormality_labels",
    )

    return any(
        directory in lower
        for directory in relevant_directories
    )


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)

    repository = config["dataset"]["repository"]
    revision = config["dataset"]["revision"]

    with Path(args.inventory).open(
        "r",
        encoding="utf-8",
    ) as file:
        inventory = json.load(file)

    selected_paths = [
        record["path"]
        for record in inventory["files"]
        if is_small_metadata_file(record["path"])
    ]

    if not selected_paths:
        raise RuntimeError(
            "No metadata or abnormality-label files were found. "
            "Inspect the repository inventory."
        )

    output_directory = Path(args.output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    downloaded: list[dict] = []

    for repository_path in tqdm(
        selected_paths,
        desc="Downloading CT-RATE metadata",
    ):
        local_path_string = hf_hub_download(
            repo_id=repository,
            repo_type="dataset",
            filename=repository_path,
            revision=revision,
            local_dir=output_directory,
        )

        local_path = Path(local_path_string)

        downloaded.append(
            {
                "repository_path": repository_path,
                "local_path": str(local_path),
                "size_bytes": local_path.stat().st_size,
                "sha256": sha256_file(local_path),
            }
        )

    report = {
        "dataset_id": "ct_rate",
        "repository": repository,
        "revision": revision,
        "downloaded_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "file_count": len(downloaded),
        "files": downloaded,
    }

    report_path = Path(args.report)

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print()
    print(f"Downloaded files: {len(downloaded)}")
    print(f"Output directory: {output_directory}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
