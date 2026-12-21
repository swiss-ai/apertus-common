"""Exact-token continuation mechanics, using supplied output rather than a server.

A native vLLM completions caller sends the entire retained prompt on every
request, enables token-ID responses, applies the special-ID mask and stops on
wait (EOS). Queued inputs enter only after wait, in delivery order (host,
result, document, user).
"""

from __future__ import annotations

import argparse

from apertus_common import (
    Call,
    CheckContext,
    Conversation,
    ParseBoundary,
    Result,
    StreamParseError,
    SystemPrompt,
    Think,
    ToolSpec,
    User,
    load_encoding,
)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("artifact")
    directory: str = args.parse_args().artifact
    if not directory:
        args.error("supply an artifact directory")
    encoding = load_encoding(directory)
    lookup = ToolSpec(
        name="lookup",
        description="Look up a short fact.",
        json_schema={"type": "object"},
    )
    history = Conversation(
        system=SystemPrompt.build(tools=[lookup]),
        items=[User(payload="Explain briefly.")],
    )
    prompt = encoding.encode_conversation(history)
    forbidden = frozenset(encoding.generation_constraints.forbidden_token_ids)
    request_settings = {
        "return_token_ids": True,
        "allowed_token_ids": [
            token for token in range(encoding.vocab_size) if token not in forbidden
        ],
    }
    # The engine's EOS is encoding.generation_constraints.eos_token_id (wait).
    # Native completions bypass the chat renderer's automatic mask setup.
    assert encoding.generation_constraints.eos_token_id == encoding.controls.wait
    assert encoding.controls.wait in request_settings["allowed_token_ids"]

    generated = encoding.encode_items(
        [Think(payload="One step."), Call(name="lookup", counter=0, payload="{}")]
    )
    parser = encoding.output_parser()
    parser.push_tokens(generated)
    output = parser.finish()
    report = output.check(context=CheckContext(prefix=history))
    assert report.ok and report.complete
    assert parser.boundary is ParseBoundary.MESSAGE_END

    # Continuing an unfinished burst: send P + O unchanged, including close.
    continuation = prompt + generated
    assert continuation == encoding.encode_conversation(
        Conversation(system=history.system, items=[*history.items, *output.items])
    )

    # Inputs cannot enter mid-burst before a wait.
    mid_burst = Conversation(
        system=history.system,
        items=[*history.items, *output.items, User(payload="Too early.")],
    ).check()
    assert [error.rule for error in mid_burst.errors] == ["conversation/wait"]

    # After wait, append queued inputs in delivery order (result before user).
    burst_tokens = [*generated, encoding.controls.wait]
    ended = encoding.parse_output(burst_tokens)
    after_wait = prompt + burst_tokens
    queued = [
        Result(name="lookup", counter=0, payload="42"),
        User(payload="Also give an example."),
    ]
    with_input = after_wait + encoding.encode_items(queued)
    assert with_input[: len(after_wait)] == after_wait
    resumed = Conversation(
        system=history.system,
        items=[*history.items, *ended.items, *queued],
    ).check()
    assert resumed.ok and resumed.complete

    # Out-of-order queued inputs (user before result) fail delivery-order checking.
    wrong_order = Conversation(
        system=history.system,
        items=[*history.items, *ended.items, *reversed(queued)],
    ).check()
    assert [error.rule for error in wrong_order.errors] == ["conversation/input-order"]

    # A logical wait requires new input before further output.
    invalid_resume = Conversation(
        system=history.system,
        items=[*history.items, *ended.items, Think(payload="Unprompted")],
    ).check()
    assert [error.rule for error in invalid_resume.errors] == ["conversation/wait"]

    # A malformed suffix is discarded at the parser's completed-message boundary.
    broken = [
        *generated,
        encoding.controls.output_start,
        *encoding.encode_text("call{"),
    ]
    recovery = encoding.output_parser()
    try:
        recovery.push_tokens(broken)
        recovery.finish()
    except StreamParseError as error:
        retained_output = broken[: error.last_valid_boundary]
        assert retained_output == generated
        assert error.completed == output
        safe_continuation = prompt + retained_output
        assert safe_continuation == continuation
    else:
        raise AssertionError("expected an incomplete header")
    print("Exact continuation, queued input, wait checks and suffix recovery passed.")


if __name__ == "__main__":
    main()
