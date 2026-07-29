from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration does not exist: {config_path}"
        )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration root must be a YAML object."
        )

    required_sections = {
        "dataset",
        "selection",
        "preprocessing",
        "quality_control",
    }

    missing = required_sections - set(config)

    if missing:
        raise ValueError(
            f"Configuration is missing sections: "
            f"{sorted(missing)}"
        )

    revision = config["dataset"].get("revision")

    if not revision:
        raise ValueError(
            "dataset.revision is missing"
        )

    if revision == "YOUR_CT_RATE_COMMIT_SHA":
        raise ValueError(
            "Replace YOUR_CT_RATE_COMMIT_SHA with the "
            "resolved Hugging Face revision."
        )

    return config
