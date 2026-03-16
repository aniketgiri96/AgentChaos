"""Tests for agent output parsing."""

from agentchaos.agent import _parse_agent_output


def test_parse_tool_call():
    text = """THOUGHT: I need to search for information
ACTION: search
INPUT: {"query": "test"}"""
    result = _parse_agent_output(text)
    assert result["thought"] == "I need to search for information"
    assert result["action"] == "search"
    assert result["input"] == {"query": "test"}


def test_parse_finish():
    text = """THOUGHT: I have the answer
FINISH: The temperature is 69.8°F"""
    result = _parse_agent_output(text)
    assert result["thought"] == "I have the answer"
    assert result["finish"] == "The temperature is 69.8°F"


def test_parse_string_input():
    text = """THOUGHT: Let me search
ACTION: search
INPUT: artificial intelligence"""
    result = _parse_agent_output(text)
    assert result["action"] == "search"
    assert result["input"] == "artificial intelligence"


def test_parse_fallback():
    text = "Here is my final answer: 42"
    result = _parse_agent_output(text)
    assert "finish" in result


def test_parse_multiline_thought():
    text = """THOUGHT: First I need to consider the problem.
The user wants weather data.
I should call the weather API.
ACTION: weather_api
INPUT: {"city": "Tokyo"}"""
    result = _parse_agent_output(text)
    assert "weather" in result["thought"].lower()
    assert result["action"] == "weather_api"
