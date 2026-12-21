"""Opt-in training-data advice for valid but usually unintended trailing bursts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

from apertus_common.checker._report import Severity, Unevaluated, Violation
from apertus_common.checker.rules._base import Rule
from apertus_common.checker.rules._view import CheckView, ViewChecker
from apertus_common.model import OutputMessage


class TrainingChecker(ViewChecker):
    """Warn when turn-based training data leaves its final output burst without a wait.

    Unfinished histories are valid Apertus 2, so this finding is a warning outside
    the conformance presets. Only the last observed item, including a supplied
    prefix, is inspected.
    """

    rules: ClassVar[tuple[Rule, ...]] = (
        Rule(
            "training/final-wait",
            "training data closes its final output burst with a wait",
            Severity.WARNING,
        ),
    )

    def check_view(self, current: CheckView) -> Iterable[Violation | Unevaluated]:
        if current.standalone or not current.items:
            return
        last_item, last_location = current.items[-1]
        if isinstance(last_item, OutputMessage):
            yield self.violation(
                "training/final-wait",
                last_location,
                "the history ends with output, so the model does not learn to stop",
            )
