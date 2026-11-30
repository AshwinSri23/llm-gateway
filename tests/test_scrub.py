"""The scrubber is the only thing standing between real prompts and a public repo, so it has its own tests."""
import copy
import json
import re

import pytest

from gateway import scrub
from gateway.config import RewriteProfile
from tests.test_rewrite_routing_queue import HERMES_TAIL, SYSTEM, TOOLS

PROFILE = RewriteProfile("hermes", tuple(re.compile(p, re.M) for p in HERMES_TAIL))


def request():
    return {"model": "default", "max_tokens": 64, "tools": TOOLS, "messages": [
        {"role": "system", "content": SYSTEM.replace("User likes short answers.", "Alice lives near Springfield and likes tea.")},
        {"role": "user", "content": "Email alice@mail.example about the invoice,\nthen open https://example.com/a?token=abc"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_zzz", "type": "function", "function": {"name": "terminal", "arguments": '{"cmd": "cat /home/alice/notes.txt", "n": 3}'}}]},
        {"role": "tool", "tool_call_id": "call_zzz", "content": "From 192.168.1.20 key sk-abcdefghijklmnopqrstuvwxyz123456"},
    ]}


def test_no_original_text_survives_in_messages():
    out = json.dumps(scrub.scrub_request(request(), PROFILE))
    for secret in ("Alice", "alice", "invoice", "Springfield", "tea", "example.com", "192.168", "sk-abc", "notes.txt"):
        assert secret not in out


def test_input_is_not_modified():
    body = request()
    before = copy.deepcopy(body)
    scrub.scrub_request(body, PROFILE)
    assert body == before


def test_structure_and_size_are_kept():
    body, out = request(), scrub.scrub_request(request(), PROFILE)
    assert [m["role"] for m in out["messages"]] == [m["role"] for m in body["messages"]]
    assert out["tools"] == TOOLS and out["max_tokens"] == 64
    user_in, user_out = body["messages"][1]["content"], out["messages"][1]["content"]
    assert len(user_in.split()) == len(user_out.split()) and user_in.count("\n") == user_out.count("\n")


def test_same_text_same_filler_different_text_different_filler():
    assert scrub.filler("one two three four") == scrub.filler("one two three four")
    assert scrub.filler("one two three four") != scrub.filler("one two three five")


def test_a_repeated_message_is_still_repeated_across_requests():
    a, b = scrub.scrub_request(request(), PROFILE), scrub.scrub_request(request(), PROFILE)
    assert a == b                                     # needed so cache-reuse tests mean something


def test_system_head_is_kept_and_tail_is_filler():
    out = scrub.scrub_request(request(), PROFILE)["messages"][0]["content"]
    assert out.startswith("You are Hermes Agent. Be direct.") and "Springfield" not in out and "MEMORY" not in out


def test_system_prompt_without_a_known_tail_is_all_filler():
    body = request()
    body["messages"][0]["content"] = "Some prompt with no markers and a name: Alice"
    assert "Alice" not in json.dumps(scrub.scrub_request(body, PROFILE))


def test_tool_call_keys_ids_are_kept_values_replaced_and_linked():
    out = scrub.scrub_request(request(), PROFILE)["messages"]
    call = out[2]["tool_calls"][0]
    args = json.loads(call["function"]["arguments"])
    assert set(args) == {"cmd", "n"} and args["n"] == 3 and "/home" not in args["cmd"]
    assert call["id"] == out[3]["tool_call_id"] == "call_1"


@pytest.mark.parametrize("text,gone", [
    ("mail bob@corp.io now", "bob@corp.io"), ("see https://a.b/c?d=e", "a.b"), ("at /home/alice/x", "alice"),
    ("host 10.1.2.3", "10.1.2.3"), ("id 123456789012345678", "123456789012345678"),
    ("call +1 (555) 123-4567", "123-4567"), ("tok " + "a1B2" * 10, "a1B2a1B2a1B2"),
])
def test_patterns(text, gone):
    assert gone not in scrub.redact(text)


def test_dates_and_ordinary_numbers_are_left_alone():
    assert scrub.redact("Monday, 2026-10-05, 18 tools, 10.7k tokens") == "Monday, 2026-10-05, 18 tools, 10.7k tokens"


def test_deny_list_blocks_output():
    out = scrub.scrub_request(request(), PROFILE)
    scrub.check_deny_list(out, ["Alice"])                # filler removed it: passes
    out["tools"][0]["function"]["name"] = "alice_tool"   # tools are kept, so a name there would survive
    with pytest.raises(scrub.ScrubError):
        scrub.check_deny_list(out, ["Alice"])
