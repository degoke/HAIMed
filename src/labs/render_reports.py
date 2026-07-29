import argparse
import asyncio
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from dateutil.parser import isoparse
from jinja2 import Environment, FileSystemLoader
from playwright.async_api import async_playwright


TEMPLATES_BY_SPLIT = {
    "train": [
        "train-basic.html",
        "train-diagnostic-centre.html",
    ],
    "validation": [
        "validation-compact.html",
    ],
    "test": [
        "test-dense.html",
    ],
}


LABORATORIES = [
    {
        "name": "Northstar Synthetic Diagnostics",
        "address": (
            "Fictional laboratory — "
            "training document"
        ),
    },
    {
        "name": "Example Community Laboratory",
        "address": (
            "Synthetic document; "
            "no real-world location"
        ),
    },
    {
        "name": "Sample Clinical Testing Centre",
        "address": (
            "Generated laboratory identity — "
            "not a real provider"
        ),
    },
]


DATE_FORMATS = [
    "%Y-%m-%d %H:%M",
    "%d %b %Y, %H:%M",
    "%d/%m/%Y %H:%M",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--canonical-directory",
        required=True,
    )

    parser.add_argument(
        "--template-directory",
        required=True,
    )

    parser.add_argument(
        "--html-directory",
        required=True,
    )

    parser.add_argument(
        "--pdf-directory",
        required=True,
    )

    parser.add_argument(
        "--image-directory",
        required=True,
    )

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--maximum",
        type=int,
        default=None,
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


def seed_from_report_id(
    report_id: str,
) -> int:
    digest = hashlib.sha256(
        report_id.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )


def display_date(
    value: str | None,
    date_format: str,
) -> str:
    if not value:
        return "Not stated"

    try:
        parsed: datetime = isoparse(value)
        return parsed.strftime(date_format)
    except (TypeError, ValueError):
        return value


def display_range(
    low: float | None,
    high: float | None,
) -> str:
    if low is not None and high is not None:
        return f"{low} – {high}"

    if low is not None:
        return f"≥ {low}"

    if high is not None:
        return f"≤ {high}"

    return "Not stated"


def display_patient_identifier(
    identifier: str,
    style: str,
) -> str:
    if style == "original":
        return identifier

    compact = identifier.replace(
        "-",
        "",
    ).replace(
        " ",
        "",
    )

    if style == "compact":
        return compact

    if style == "grouped":
        return "-".join(
            compact[index:index + 4]
            for index in range(
                0,
                len(compact),
                4,
            )
        )

    return identifier


def render_context(
    report: dict[str, Any],
    split: str,
) -> tuple[
    dict[str, Any],
    str,
    int,
]:
    seed = seed_from_report_id(
        report["report_id"]
    )

    rng = random.Random(seed)

    allowed_templates = TEMPLATES_BY_SPLIT[
        split
    ]

    template_name = rng.choice(
        allowed_templates
    )

    laboratory = rng.choice(LABORATORIES)
    date_format = rng.choice(DATE_FORMATS)

    identifier_style = rng.choice(
        [
            "original",
            "compact",
            "grouped",
        ]
    )

    tests = []

    for test in report["tests"]:
        displayed = dict(test)
        displayed["display_range"] = (
            display_range(
                test["reference_low"],
                test["reference_high"],
            )
        )
        tests.append(displayed)

    # Presentation ordering may change, but the test
    # values and identities remain unchanged.
    if rng.choice([True, False]):
        tests.sort(
            key=lambda item: item["name"]
        )

    context = {
        "laboratory": laboratory,
        "report": report,
        "display_patient_id": (
            display_patient_identifier(
                report["patient"]["identifier"],
                identifier_style,
            )
        ),
        "display_collection_time": (
            display_date(
                report["collection_time"],
                date_format,
            )
        ),
        "tests": tests,
    }

    return context, template_name, seed


def pdf_first_page_to_png(
    pdf_path: Path,
    png_path: Path,
) -> tuple[int, int]:
    document = pdfium.PdfDocument(
        str(pdf_path)
    )

    if len(document) < 1:
        raise ValueError(
            f"PDF contains no pages: {pdf_path}"
        )

    page = document[0]
    bitmap = page.render(scale=2.0)
    image = bitmap.to_pil()

    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(
        png_path,
        format="PNG",
    )

    width, height = image.size

    page.close()
    document.close()

    return width, height


async def main_async() -> None:
    args = parse_arguments()

    canonical_directory = Path(
        args.canonical_directory
    )

    template_directory = Path(
        args.template_directory
    )

    html_directory = Path(
        args.html_directory
    )

    pdf_directory = Path(
        args.pdf_directory
    )

    image_directory = Path(
        args.image_directory
    )

    environment = Environment(
        loader=FileSystemLoader(
            template_directory
        ),
        autoescape=True,
    )

    report_paths = sorted(
        canonical_directory.rglob("*.json")
    )

    if args.maximum is not None:
        report_paths = report_paths[
            :args.maximum
        ]

    manifest_items = []
    rejected = []

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=True
        )

        page = await browser.new_page()

        for report_path in report_paths:
            try:
                split = report_path.parent.name

                if split not in TEMPLATES_BY_SPLIT:
                    raise ValueError(
                        "Canonical report must be "
                        "inside train, validation "
                        "or test directory."
                    )

                report = read_json(report_path)

                (
                    context,
                    template_name,
                    seed,
                ) = render_context(
                    report,
                    split,
                )

                template = environment.get_template(
                    template_name
                )

                html = template.render(**context)

                report_id = report["report_id"]

                html_path = (
                    html_directory
                    / split
                    / f"{report_id}.html"
                )

                pdf_path = (
                    pdf_directory
                    / split
                    / f"{report_id}.pdf"
                )

                image_path = (
                    image_directory
                    / split
                    / f"{report_id}.png"
                )

                html_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                pdf_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                html_path.write_text(
                    html,
                    encoding="utf-8",
                )

                await page.goto(
                    html_path.resolve().as_uri(),
                    wait_until="networkidle",
                )

                await page.pdf(
                    path=str(pdf_path),
                    format="A4",
                    print_background=True,
                    prefer_css_page_size=True,
                )

                width, height = (
                    pdf_first_page_to_png(
                        pdf_path,
                        image_path,
                    )
                )

                manifest_items.append(
                    {
                        "report_id": report_id,
                        "patient_id": report[
                            "provenance"
                        ]["patient_id"],
                        "split": split,
                        "canonical_path": str(
                            report_path
                        ),
                        "template_id": (
                            template_name
                        ),
                        "seed": seed,
                        "html_path": str(
                            html_path
                        ),
                        "pdf_path": str(
                            pdf_path
                        ),
                        "clean_image_path": str(
                            image_path
                        ),
                        "image_width": width,
                        "image_height": height,
                    }
                )

            except Exception as error:
                rejected.append(
                    {
                        "canonical_path": str(
                            report_path
                        ),
                        "reason": str(error),
                    }
                )

        await browser.close()

    write_json(
        Path(args.manifest),
        {
            "schema_version": "1.0.0",
            "documents": manifest_items,
            "rejected": rejected,
        },
    )

    print(
        f"Documents rendered: "
        f"{len(manifest_items)}"
    )
    print(f"Rejected: {len(rejected)}")


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
