from pathlib import Path

import yaml


REGISTRY_PATH = Path("data/registry/sources.yaml")


def main() -> None:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Registry does not exist: {REGISTRY_PATH}"
        )

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        registry = yaml.safe_load(file)

    if not isinstance(registry, dict):
        raise ValueError("Registry must be a YAML object")

    if "registry_version" not in registry:
        raise ValueError("registry_version is missing")

    sources = registry.get("sources")

    if not isinstance(sources, list):
        raise ValueError("sources must be a list")

    seen_ids: set[str] = set()

    for source in sources:
        dataset_id = source.get("dataset_id")

        if not dataset_id:
            raise ValueError("A source is missing dataset_id")

        if dataset_id in seen_ids:
            raise ValueError(
                f"Duplicate dataset_id: {dataset_id}"
            )

        seen_ids.add(dataset_id)

    print(f"Registry version: {registry['registry_version']}")
    print(f"Number of registered sources: {len(sources)}")
    print("Dataset IDs:")

    for dataset_id in sorted(seen_ids):
        print(f"  - {dataset_id}")

    print("Registry validation passed.")


if __name__ == "__main__":
    main()
