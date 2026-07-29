import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import (
    Image,
    ImageEnhance,
    ImageFilter,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--render-manifest",
        required=True,
    )

    parser.add_argument(
        "--output-directory",
        required=True,
    )

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--split",
        default="train",
    )

    parser.add_argument(
        "--level",
        type=int,
        default=2,
        choices=[1, 2, 3],
    )

    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def stable_seed(
    report_id: str,
    level: int,
) -> int:
    digest = hashlib.sha256(
        f"{report_id}:degradation:{level}".encode(
            "utf-8"
        )
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )


def rotate(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    angle = rng.uniform(-3.0, 3.0)

    result = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor="white",
    )

    return result, {
        "name": "rotation",
        "angle_degrees": angle,
    }


def blur(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    radius = rng.uniform(0.3, 1.2)

    return (
        image.filter(
            ImageFilter.GaussianBlur(radius)
        ),
        {
            "name": "gaussian_blur",
            "radius": radius,
        },
    )


def brightness(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    factor = rng.uniform(0.80, 1.18)

    return (
        ImageEnhance.Brightness(
            image
        ).enhance(factor),
        {
            "name": "brightness",
            "factor": factor,
        },
    )


def contrast(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    factor = rng.uniform(0.78, 1.25)

    return (
        ImageEnhance.Contrast(
            image
        ).enhance(factor),
        {
            "name": "contrast",
            "factor": factor,
        },
    )


def jpeg_reencode(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    quality = rng.randint(55, 90)
    buffer = io.BytesIO()

    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=quality,
    )

    buffer.seek(0)

    result = Image.open(buffer).convert("RGB")

    return result, {
        "name": "jpeg",
        "quality": quality,
    }


def gaussian_noise(
    image: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, dict[str, Any]]:
    standard_deviation = rng.uniform(
        1.5,
        5.0,
    )

    array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    numpy_rng = np.random.default_rng(
        rng.randrange(0, 2**32)
    )

    noise = numpy_rng.normal(
        loc=0.0,
        scale=standard_deviation,
        size=array.shape,
    )

    noisy = np.clip(
        array + noise,
        0,
        255,
    ).astype(np.uint8)

    return (
        Image.fromarray(noisy),
        {
            "name": "gaussian_noise",
            "standard_deviation": (
                standard_deviation
            ),
        },
    )


TRANSFORMATIONS = [
    rotate,
    blur,
    brightness,
    contrast,
    jpeg_reencode,
    gaussian_noise,
]


def transform_count(level: int) -> int:
    return {
        1: 1,
        2: 2,
        3: 4,
    }[level]


def degrade(
    image: Image.Image,
    rng: random.Random,
    level: int,
) -> tuple[
    Image.Image,
    list[dict[str, Any]],
]:
    selected = rng.sample(
        TRANSFORMATIONS,
        k=transform_count(level),
    )

    output = image.convert("RGB")
    applied = []

    for transformation in selected:
        output, parameters = transformation(
            output,
            rng,
        )

        applied.append(parameters)

    return output, applied


def main() -> None:
    args = parse_arguments()

    render_manifest = read_json(
        Path(args.render_manifest)
    )

    output_directory = Path(
        args.output_directory
    )

    generated = []
    rejected = []

    for item in render_manifest["documents"]:
        if item["split"] != args.split:
            continue

        try:
            report_id = item["report_id"]
            clean_path = Path(
                item["clean_image_path"]
            )

            seed = stable_seed(
                report_id,
                args.level,
            )

            rng = random.Random(seed)

            with Image.open(clean_path) as source:
                degraded, transformations = degrade(
                    source,
                    rng,
                    args.level,
                )

            if (
                degraded.width < 100
                or degraded.height < 100
            ):
                raise ValueError(
                    "Invalid degraded dimensions."
                )

            output_path = (
                output_directory
                / args.split
                / (
                    f"{report_id}"
                    f"-level-{args.level}.png"
                )
            )

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            degraded.save(
                output_path,
                format="PNG",
            )

            generated.append(
                {
                    "report_id": report_id,
                    "patient_id": item[
                        "patient_id"
                    ],
                    "split": item["split"],
                    "canonical_path": item[
                        "canonical_path"
                    ],
                    "clean_image_path": str(
                        clean_path
                    ),
                    "degraded_image_path": str(
                        output_path
                    ),
                    "level": args.level,
                    "seed": seed,
                    "transformations": (
                        transformations
                    ),
                    "width": degraded.width,
                    "height": degraded.height,
                }
            )

        except Exception as error:
            rejected.append(
                {
                    "report_id": item.get(
                        "report_id"
                    ),
                    "reason": str(error),
                }
            )

    write_json(
        Path(args.manifest),
        {
            "schema_version": "1.0.0",
            "images": generated,
            "rejected": rejected,
        },
    )

    print(
        f"Degraded images generated: "
        f"{len(generated)}"
    )
    print(f"Rejected: {len(rejected)}")


if __name__ == "__main__":
    main()
