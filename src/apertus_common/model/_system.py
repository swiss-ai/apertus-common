"""System configuration and tool declarations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Self

from pydantic import Field

from apertus_common.model._base import (
    ImmutableList,
    LossWeight,
    Model,
    NonEmptyHeaderValue,
    UnicodeScalarString,
)
from apertus_common.model._primitives import FiniteJsonObject

if TYPE_CHECKING:
    from apertus_common.checker import CheckMode, CheckOptions


class ToolSpec(Model, frozen=True):
    name: NonEmptyHeaderValue
    description: UnicodeScalarString
    json_schema: FiniteJsonObject = Field(
        validation_alias="schema", serialization_alias="schema"
    )
    policy: UnicodeScalarString | None = None


class SystemPrompt(Model, frozen=True):
    identity: UnicodeScalarString | None = None
    behavior: UnicodeScalarString | None = None
    tools: ImmutableList[ToolSpec] = Field(default_factory=tuple)
    environment: UnicodeScalarString | None = None
    loss_weight: LossWeight = None

    @classmethod
    def build(
        cls,
        *,
        identity: str | None = None,
        behavior: str | None = None,
        tools: Sequence[ToolSpec] = (),
        environment: str | None = None,
        loss_weight: float | None = None,
        check: CheckMode | CheckOptions | None = None,
    ) -> Self:
        from apertus_common.model._base import apply_model_check

        result = cls.model_validate(
            {
                "identity": identity,
                "behavior": behavior,
                "tools": tools,
                "environment": environment,
                "loss_weight": loss_weight,
            }
        )
        return apply_model_check(result, check)
