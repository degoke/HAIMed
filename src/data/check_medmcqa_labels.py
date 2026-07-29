import argparse
from collections import Counter

from datasets import load_dataset


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset = load_dataset(
        "openlifescienceai/medmcqa",
        revision=args.revision,
    )

    train = dataset["train"]

    labels = Counter(train["cop"])

    print("Observed cop values:")
    for label, count in sorted(labels.items()):
        print(f"  {label}: {count}")

    print("\nFirst ten examples:")

    for index in range(10):
        row = train[index]

        print("\n" + "=" * 70)
        print(f"Index: {index}")
        print(f"Question: {row['question']}")
        print(f"0 / A: {row['opa']}")
        print(f"1 / B: {row['opb']}")
        print(f"2 / C: {row['opc']}")
        print(f"3 / D: {row['opd']}")
        print(f"Raw correct option: {row['cop']}")
        print(f"Source explanation: {row.get('exp')}")


if __name__ == "__main__":
    main()
