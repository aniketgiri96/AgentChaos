"""Tests for the mock tool environment."""

from agentchaos.tools import calculator, database_query, dispatch, email_sender, search, weather_api, web_scraper


def test_search_returns_results():
    result = search("artificial intelligence")
    assert "results" in result
    assert len(result["results"]) >= 3
    for r in result["results"]:
        assert "title" in r
        assert "snippet" in r
        assert "url" in r


def test_search_deterministic():
    r1 = search("test query")
    r2 = search("test query")
    assert r1 == r2


def test_calculator_basic():
    assert calculator("2 + 3")["result"] == 5.0
    assert calculator("10 * 5")["result"] == 50.0
    assert calculator("100 / 4")["result"] == 25.0


def test_calculator_complex():
    result = calculator("21 * 9/5 + 32")
    assert abs(result["result"] - 69.8) < 0.001


def test_calculator_error():
    result = calculator("import os")
    assert "error" in result


def test_weather_api_schema():
    result = weather_api("Tokyo")
    assert "city" in result
    assert "temp" in result
    assert "condition" in result
    assert "humidity" in result
    assert result["city"] == "Tokyo"


def test_database_query_schema():
    result = database_query("SELECT * FROM employees")
    assert "columns" in result
    assert "rows" in result
    assert "row_count" in result
    assert len(result["rows"]) == result["row_count"]


def test_web_scraper_schema():
    result = web_scraper("https://example.com")
    assert "url" in result
    assert "title" in result
    assert "content" in result
    assert "items" in result


def test_email_sender_success():
    result = email_sender({"to": "user@example.com", "body": "Hello"})
    assert result["status"] == "sent"
    assert "message_id" in result


def test_email_sender_invalid():
    result = email_sender("invalid-email")
    assert result["status"] == "failed"


def test_dispatch_known_tool():
    result = dispatch("search", "test")
    assert "results" in result


def test_dispatch_unknown_tool():
    result = dispatch("nonexistent", "test")
    assert result["error"] == "unknown_tool"


def test_dispatch_dict_input():
    result = dispatch("weather_api", {"city": "London"})
    assert result["city"] == "London"
