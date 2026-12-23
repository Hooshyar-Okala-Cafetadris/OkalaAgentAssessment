"""Strict contracts for extracting Telegram exam request details."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator


class _StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExamTemplateOption(_StrictSchema):
    id: StrictInt = Field(gt=0)
    name: StrictStr = Field(min_length=1, max_length=200)


class TelegramAgentInput(_StrictSchema):
    message: StrictStr = Field(min_length=1, max_length=8000)
    templates: list[ExamTemplateOption] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def validate_request(self) -> "TelegramAgentInput":
        if not self.message.strip():
            raise ValueError("message must not be blank")
        ids = [template.id for template in self.templates]
        if len(ids) != len(set(ids)):
            raise ValueError("template ids must be unique")
        return self


class CandidateDetails(_StrictSchema):
    first_name: StrictStr | None = Field(default=None, max_length=100)
    last_name: StrictStr | None = Field(default=None, max_length=100)
    phone: StrictStr | None = Field(default=None, max_length=50)
    email: StrictStr | None = Field(default=None, max_length=254)


class TelegramAgentOutput(_StrictSchema):
    status: Literal["complete", "needs_clarification"]
    candidate: CandidateDetails
    exam_template_id: StrictInt | None = Field(default=None, gt=0)
    missing_fields: list[Literal["first_name", "last_name", "contact", "exam_template_id"]]
    clarification_question: StrictStr | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_state(self) -> "TelegramAgentOutput":
        if self.status == "complete":
            if (
                not self.candidate.first_name
                or not self.candidate.first_name.strip()
                or not self.candidate.last_name
                or not self.candidate.last_name.strip()
                or not (self.candidate.phone or self.candidate.email)
                or self.exam_template_id is None
                or self.missing_fields
                or self.clarification_question is not None
            ):
                raise ValueError("complete output must contain all required details")
        else:
            if (
                not self.missing_fields
                or self.exam_template_id is not None
                or not self.clarification_question
                or not self.clarification_question.strip()
            ):
                raise ValueError("clarification output must identify missing information")
        return self
