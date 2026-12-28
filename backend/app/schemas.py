"""Bounded request schemas and explicit normalization of account identifiers."""

from typing import Annotated, Literal
import re
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Email = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=254)]
Password = Annotated[str, StringConstraints(min_length=8, max_length=128)]
Interests = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]
Mode = Literal["auto", "popularity", "content", "collaborative", "hybrid", "diverse"]
FieldName = Literal["all", "title", "abstract", "tag"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(Input):
    email: Email
    password: Password

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address")
        return value.casefold()


class Registration(Credentials):
    name: Name


class ProfileUpdate(Input):
    name: Name
    interests: Interests
