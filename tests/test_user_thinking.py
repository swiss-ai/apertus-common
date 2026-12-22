"""Each user message carries the thinking level of the model's answer to it."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from apertus_common import (
    Conversation,
    Reply,
    SystemPrompt,
    Think,
    Thinking,
    User,
    Wait,
    render_str,
)
from apertus_common.errors import AdapterError
from apertus_common.formats import from_openai, to_openai


def test_user_level_defaults_to_medium_and_always_renders():
    user = User(payload="Hi")
    assert user.thinking is Thinking.MEDIUM
    conversation = Conversation(items=[user])
    assert render_str(conversation) == '<|in|>user{"thinking":"medium"}<|hdr|>Hi<|/in|>'
    record = json.loads(conversation.to_json())["items"][0]
    assert record == {"type": "user", "payload": "Hi", "thinking": "medium"}


@pytest.mark.parametrize("level", list(Thinking))
def test_user_level_renders_as_compact_header(level):
    conversation = Conversation(items=[User(payload="Hi", thinking=level)])
    assert (
        render_str(conversation)
        == f'<|in|>user{{"thinking":"{level.value}"}}<|hdr|>Hi<|/in|>'
    )


def test_each_user_turn_sets_its_own_level():
    conversation = (
        Conversation.builder()
        .system(SystemPrompt.build(behavior="Be brief."))
        .user("Quick question", thinking="low")
        .think("")
        .reply("Yes")
        .wait()
        .user("Now prove it", thinking="high")
        .think("Step by step")
        .reply("Proof")
        .wait()
        .user("Thanks")
        .reply("Welcome")
        .wait()
        .build(check="full")
    )
    rendered = render_str(conversation)
    assert rendered.startswith(
        '<|in|>system<|hdr|>{"behavior":"Be brief.","tools":[]}<|/in|>'
    )
    assert '<|in|>user{"thinking":"low"}<|hdr|>Quick question<|/in|>' in rendered
    assert '<|in|>user{"thinking":"high"}<|hdr|>Now prove it<|/in|>' in rendered
    assert '<|in|>user{"thinking":"medium"}<|hdr|>Thanks<|/in|>' in rendered


@pytest.mark.parametrize("value", ["max", "", "HIGH", 1, True, None])
def test_user_level_rejects_unknown_and_non_string_values(value):
    with pytest.raises(ValidationError):
        User(payload="Hi", thinking=value)


def test_user_level_json_round_trip_and_schema():
    conversation = Conversation(
        items=[
            User(payload="Hi", thinking="high"),
            Think(payload="t"),
            Reply(payload="r"),
            Wait(),
        ]
    )
    record = json.loads(conversation.to_json())
    assert record["items"][0] == {"type": "user", "payload": "Hi", "thinking": "high"}
    assert Conversation.from_json(conversation.to_json()) == conversation
    validator = Draft202012Validator(Conversation.model_json_schema())
    assert validator.is_valid(record)
    record["items"][0]["thinking"] = "max"
    assert not validator.is_valid(record)
    # A stored user message without a level loads at the standard level.
    loaded = User.from_json('{"type":"user","payload":"Hi"}')
    assert loaded.thinking is Thinking.MEDIUM


def test_user_builder_sets_thinking():
    user = User.builder().payload("Hi").thinking("low").build()
    assert user == User(payload="Hi", thinking=Thinking.LOW)


def test_openai_request_level_is_the_default_of_each_user_message():
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Prove it", "reasoning_effort": "high"},
    ]
    levels = [
        [
            i.thinking.value
            for i in from_openai(messages, **kw).value.items
            if isinstance(i, User)
        ]
        for kw in ({}, {"reasoning_effort": "low"})
    ]
    assert levels == [["medium", "high"], ["low", "high"]]


def test_to_openai_writes_one_level_per_request_or_per_message():
    same = Conversation(
        items=[User(payload="a", thinking="low"), Reply(payload="b"), Wait()]
    )
    request = to_openai(same).value
    assert request["reasoning_effort"] == "low"
    assert "reasoning_effort" not in request["messages"][0]
    mixed = Conversation(
        items=[
            User(payload="a", thinking="low"),
            Reply(payload="b"),
            Wait(),
            User(payload="c", thinking="high"),
        ]
    )
    request = to_openai(mixed).value
    assert "reasoning_effort" not in request
    assert [m.get("reasoning_effort") for m in request["messages"]] == [
        "low",
        None,
        "high",
    ]
    assert from_openai(request["messages"]).value.items == mixed.items


@pytest.mark.parametrize("level", ["max", "HIGH"])
def test_openai_rejects_unknown_levels(level):
    with pytest.raises(AdapterError):
        from_openai([{"role": "user", "content": "Hi", "reasoning_effort": level}])
    with pytest.raises(AdapterError):
        from_openai([{"role": "user", "content": "Hi"}], reasoning_effort=level)
