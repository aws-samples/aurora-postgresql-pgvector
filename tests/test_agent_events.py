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


def test_one_result_is_singular_and_none_is_plural():
    assert describe_result({"results": [1]}) == "1 result"
    assert describe_result({"results": []}) == "0 results"


def test_text_that_is_not_a_json_object_becomes_an_error():
    assert parse_result(block("not json")) == {"error": "not json"}
    assert parse_result(block("[1, 2]")) == {"error": "[1, 2]"}


def rows_result(*texts: str, status: str = "success") -> dict:
    return {"status": status, "content": [{"text": text} for text in texts]}


def test_a_tool_that_returns_rows_has_one_json_object_per_text_block():
    from workshop_common.agent_events import describe_rows, parse_rows

    books = '{"category": "Books", "revenue": 12.5}'
    payload = parse_rows(rows_result(books, '{"category": "Toys"}'))

    assert payload == {"rows": [{"category": "Books", "revenue": 12.5}, {"category": "Toys"}]}
    assert describe_rows(payload) == "2 rows"
    assert describe_rows({"rows": [{"n": 1}]}) == "1 row"
    assert describe_rows({"rows": []}) == "0 rows"


def test_a_block_holding_a_json_list_adds_each_row():
    from workshop_common.agent_events import parse_rows

    assert parse_rows(rows_result('[{"a": 1}, {"a": 2}]')) == {"rows": [{"a": 1}, {"a": 2}]}


def test_the_servers_single_error_row_and_failed_calls_become_an_error():
    from workshop_common.agent_events import describe_rows, parse_rows

    server_error = parse_rows(rows_result('{\n  "error": "permission denied for table orders"\n}'))
    failed = parse_rows(rows_result("Tool execution failed: Invalid table name", status="error"))
    garbled = parse_rows(rows_result("not json"))

    assert describe_rows(server_error) == "error: permission denied for table orders"
    assert failed == {"error": "Tool execution failed: Invalid table name"}
    assert garbled == {"error": "not json"}


def test_a_result_with_no_rows_is_an_empty_list():
    from workshop_common.agent_events import parse_rows

    assert parse_rows({"status": "success", "content": []}) == {"rows": []}
