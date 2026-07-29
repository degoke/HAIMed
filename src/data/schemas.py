from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class SourceReference(BaseModel):
    dataset_id: str = Field(min_length=1)
    source_example_id: str = Field(min_length=1)
    source_split: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)


class Governance(BaseModel):
    licence: str = Field(min_length=1)
    allowed_for_training: bool
    allowed_for_redistribution: bool | None


class ProcessingInformation(BaseModel):
    pipeline_version: str = Field(min_length=1)
    transformations: list[str]


class CanonicalTextExample(BaseModel):
    schema_version: Literal["1.0.0"]
    example_id: str = Field(min_length=1)
    task: Literal[
        "medical_mcq",
        "evidence_qa",
        "medical_instruction",
        "general_instruction",
    ]
    source: SourceReference
    messages: list[Message]
    target: dict[str, Any]
    metadata: dict[str, Any]
    governance: Governance
    processing: ProcessingInformation

    @model_validator(mode="after")
    def validate_messages(self) -> "CanonicalTextExample":
        roles = [message.role for message in self.messages]

        if roles != ["system", "user", "assistant"]:
            raise ValueError(
                "Messages must appear in this exact order: "
                "system, user, assistant"
            )

        return self
