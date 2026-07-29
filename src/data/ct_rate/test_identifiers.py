from src.data.ct_rate.identifiers import (
    parse_study_or_volume_id,
    parse_volume_id,
)


def main() -> None:
    volume = parse_volume_id(
        "train_53_a_1.nii.gz"
    )

    assert volume.patient_id == "train_53"
    assert volume.study_id == "train_53_a"
    assert volume.volume_id == "train_53_a_1"
    assert volume.reconstruction_id == 1

    study = parse_study_or_volume_id(
        "train_53_a"
    )

    assert study.patient_id == "train_53"
    assert study.study_id == "train_53_a"
    assert study.volume_id is None
    assert study.reconstruction_id is None

    validation_volume = parse_volume_id(
        "valid_12_b_3"
    )

    assert validation_volume.patient_id == "valid_12"
    assert validation_volume.study_id == "valid_12_b"
    assert validation_volume.reconstruction_id == 3

    print("Identifier parser tests passed.")


if __name__ == "__main__":
    main()
