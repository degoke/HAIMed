from datetime import datetime
from typing import Any

from dateutil.parser import isoparse


def code_display(
    codeable_concept: dict[str, Any] | None,
) -> str | None:
    if not codeable_concept:
        return None

    text = codeable_concept.get("text")

    if text:
        return str(text).strip()

    for coding in codeable_concept.get("coding", []):
        display = coding.get("display")

        if display:
            return str(display).strip()

        code = coding.get("code")

        if code:
            return str(code).strip()

    return None


def first_code(
    codeable_concept: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not codeable_concept:
        return None

    codings = codeable_concept.get("coding", [])

    if not codings:
        return None

    coding = codings[0]

    return {
        "system": coding.get("system"),
        "code": coding.get("code"),
        "display": coding.get("display"),
    }


def reference_id(
    reference: dict[str, Any] | None,
) -> str | None:
    if not reference:
        return None

    value = reference.get("reference")

    if not value:
        return None

    return str(value).split("/")[-1]


def parse_datetime(
    value: str | None,
) -> datetime | None:
    if not value:
        return None

    try:
        return isoparse(value)
    except (TypeError, ValueError):
        return None


def date_key(value: str | None) -> tuple[int, datetime | str]:
    parsed = parse_datetime(value)

    if parsed is not None:
        return (0, parsed)

    return (1, value or "")


def resource_date(
    resource: dict[str, Any],
) -> str | None:
    candidates = [
        resource.get("effectiveDateTime"),
        resource.get("issued"),
        resource.get("recordedDate"),
        resource.get("onsetDateTime"),
        resource.get("performedDateTime"),
        resource.get("authoredOn"),
        resource.get("created"),
        resource.get("date"),
        resource.get("period", {}).get("start"),
        resource.get("effectivePeriod", {}).get("start"),
        resource.get("performedPeriod", {}).get("start"),
        resource.get("onsetPeriod", {}).get("start"),
    ]

    return next(
        (value for value in candidates if value),
        None,
    )


def patient_name(patient: dict[str, Any]) -> str:
    names = patient.get("name", [])

    if not names:
        return "Unknown synthetic patient"

    name = names[0]
    given = " ".join(name.get("given", []))
    family = name.get("family", "")

    complete = f"{given} {family}".strip()

    return complete or "Unknown synthetic patient"
