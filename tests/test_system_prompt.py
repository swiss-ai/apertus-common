"""The system prompt carries no thinking level: user messages do."""

import pytest
from pydantic import ValidationError

from apertus_common import SystemPrompt, Thinking, ToolSpec


def test_system_prompt_has_no_thinking():
    assert SystemPrompt() == SystemPrompt.build() == SystemPrompt.builder().build()
    assert SystemPrompt.from_json("{}") == SystemPrompt()
    assert "thinking" not in SystemPrompt.build().to_json()
    for value in ("medium", Thinking.HIGH):
        with pytest.raises(ValidationError):
            SystemPrompt(thinking=value)
        with pytest.raises(ValueError, match="no builder field"):
            SystemPrompt.builder().thinking(value)
    with pytest.raises(ValidationError):
        SystemPrompt.from_json('{"thinking":"medium","tools":[]}')


def test_tool_declaration_requires_description_and_preserves_schema():
    tool = ToolSpec(
        name="tool", description="Description", json_schema={"type": "object"}
    )
    assert '"schema":' in tool.to_json()
    assert ToolSpec.from_json(tool.to_json()) == tool
    assert SystemPrompt.builder().tool(tool).build().tools == [tool]
    with pytest.raises(ValidationError):
        ToolSpec(name="tool", json_schema={})
