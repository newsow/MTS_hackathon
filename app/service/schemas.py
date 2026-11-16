from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .vendor.dates import parse_iso

ShortText = Annotated[str, Field(min_length=1, max_length=512)]
Attribute = Literal["service_state", "tariff", "ticket_status", "action", "agreement"]


class Turn(BaseModel):
    idx: Annotated[int, Field(strict=True, ge=0)]
    speaker: Literal["operator", "client"]
    text: Annotated[str, Field(max_length=20000)]


class Series(BaseModel):
    account_id: ShortText
    call_index: Annotated[int, Field(ge=0)]
    series_len: Annotated[int, Field(ge=1)]

class Call(BaseModel):
    # Official input may contain gold facts. Never pass them to inference.
    model_config = ConfigDict(extra="ignore")
    call_id: ShortText
    started_at: str
    turns: Annotated[list[Turn], Field(min_length=1, max_length=512)]
    duration_sec: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    series: Series | None = None
    noise_level: Annotated[float, Field(ge=0, le=1)] | None = None

    @field_validator("started_at")
    @classmethod
    def date(cls, value):
        parse_iso(value)
        return value

    @model_validator(mode="after")
    def valid_turns(self):
        ids = [t.idx for t in self.turns]
        if ids != sorted(set(ids)):
            raise ValueError("Turn indices must be unique and increasing")
        if sum(len(t.text) for t in self.turns) > 100000:
            raise ValueError("Transcript exceeds 100000 characters")
        return self


class FactObject(BaseModel):
    id: str
    type: Literal["service", "device", "ticket", "client", "other"]
    # Official schema.md explicitly permits an unnamed object.
    name: Annotated[str, Field(max_length=512)]


class Source(BaseModel):
    turn_idx: int
    span: tuple[int, int] | None = None
    quote: str | None = None


class Fact(BaseModel):
    object: FactObject
    attribute: Attribute
    value: Annotated[str, Field(min_length=1, max_length=10000)]
    polarity: Literal[-1, 1]
    speaker: Literal["operator", "client"]
    valid_from: str
    valid_to: str | None
    source: Source

    @model_validator(mode="after")
    def interval(self):
        start = parse_iso(self.valid_from)
        if self.valid_to is not None and parse_iso(self.valid_to) < start:
            raise ValueError("Negative interval")
        return self


class Prediction(Call):
    facts: list[Fact]


class Batch(BaseModel):
    calls: Annotated[list[Call], Field(min_length=1, max_length=16)]

    @model_validator(mode="after")
    def unique(self):
        if len({c.call_id for c in self.calls}) != len(self.calls):
            raise ValueError("Duplicate call_id in batch")
        if sum(len(t.text) for c in self.calls for t in c.turns) > 200000:
            raise ValueError("Batch exceeds 200000 characters")
        return self
