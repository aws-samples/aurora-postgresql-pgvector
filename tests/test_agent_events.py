"""Tests for the pure message helpers the labs share."""

from workshop_common.agent_events import describe_result, parse_result, tool_results, tool_uses


def block(text: str) -> dict:
    return {"content": [{"text": text}]}


def test_tool_uses_and_results_are_read_from_a_message():
    use = {"toolUseId": "a", "name": "x", "input": {}}
    done = {"toolUseId": "a", "content": []}
    assert tool_uses({"content": [{"text": "hi"}, {"toolUse": use}]}) == [use]
    assert tool_results({"content": [{"toolResult": done}]}) == [done]
    assert tool_uses({}) == [] and tool_results({}) == []


def test_results_are_parsed_and_described():
    assert describe_result(parse_result(block('{"results": [1, 2]}'))) == "2 results"
    assert describe_result(parse_result(block('{"summary": "x"}'))) == "summary"
    assert describe_result(parse_result(block('{"error": "no table"}'))) == "error: no table"


def test_text_that_is_not_a_json_object_becomes_an_error():
    assert parse_result(block("not json")) == {"error": "not json"}
    assert parse_result(block("[1, 2]")) == {"error": "[1, 2]"}
