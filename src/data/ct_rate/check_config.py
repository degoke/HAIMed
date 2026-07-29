import argparse
import json

from src.data.ct_rate.load_config import load_config


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    config = load_config(args.config)

    print(
        json.dumps(
            config,
            indent=2,
        )
    )

    print()
    print("Configuration loaded successfully.")


if __name__ == "__main__":
    main()
