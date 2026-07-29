import re
from dataclasses import asdict, dataclass
from pathlib import Path


VOLUME_PATTERN = re.compile(
    r"^(?P<patient_id>.+)_(?P<study_suffix>[a-zA-Z]+)"
    r"_(?P<reconstruction_id>[0-9]+)$"
)

STUDY_PATTERN = re.compile(
    r"^(?P<patient_id>.+)_(?P<study_suffix>[a-zA-Z]+)$"
)


@dataclass(frozen=True)
class ParsedIdentifier:
    patient_id: str
    study_id: str
    volume_id: str | None
    reconstruction_id: int | None

    def to_dict(self) -> dict:
        return asdict(self)


def remove_nifti_suffix(value: str) -> str:
    """
    Remove either .nii.gz or .nii from a filename.

    Path.stem alone is insufficient for .nii.gz because it would
    turn example.nii.gz into example.nii.
    """
    name = Path(value).name

    lower = name.casefold()

    if lower.endswith(".nii.gz"):
        return name[:-7]

    if lower.endswith(".nii"):
        return name[:-4]

    return name


def normalize_identifier(value: object) -> str:
    """
    Convert a CSV or repository identifier to a clean string.
    """
    normalized = str(value).strip()

    if not normalized:
        raise ValueError("Identifier is empty.")

    return remove_nifti_suffix(normalized)


def parse_volume_id(value: object) -> ParsedIdentifier:
    """
    Parse an identifier such as:

        train_53_a_1

    into:

        patient_id = train_53
        study_id = train_53_a
        volume_id = train_53_a_1
        reconstruction_id = 1
    """
    volume_id = normalize_identifier(value)

    match = VOLUME_PATTERN.fullmatch(volume_id)

    if match is None:
        raise ValueError(
            f"Could not parse volume identifier: {volume_id!r}. "
            "Expected an identifier ending with a study suffix "
            "and numeric reconstruction, such as train_53_a_1."
        )

    patient_id = match.group("patient_id")
    study_suffix = match.group("study_suffix")
    reconstruction_id = int(
        match.group("reconstruction_id")
    )

    study_id = f"{patient_id}_{study_suffix}"

    return ParsedIdentifier(
        patient_id=patient_id,
        study_id=study_id,
        volume_id=volume_id,
        reconstruction_id=reconstruction_id,
    )


def parse_study_or_volume_id(
    value: object,
) -> ParsedIdentifier:
    """
    Accept either:

        train_53_a
        train_53_a_1

    This is useful because a label file may identify studies while
    the repository identifies exact reconstructions.
    """
    identifier = normalize_identifier(value)

    volume_match = VOLUME_PATTERN.fullmatch(identifier)

    if volume_match is not None:
        return parse_volume_id(identifier)

    study_match = STUDY_PATTERN.fullmatch(identifier)

    if study_match is None:
        raise ValueError(
            f"Could not parse study or volume identifier: "
            f"{identifier!r}"
        )

    patient_id = study_match.group("patient_id")
    study_suffix = study_match.group("study_suffix")
    study_id = f"{patient_id}_{study_suffix}"

    return ParsedIdentifier(
        patient_id=patient_id,
        study_id=study_id,
        volume_id=None,
        reconstruction_id=None,
    )
