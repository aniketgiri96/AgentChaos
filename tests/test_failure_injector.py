"""Tests for the failure injector."""

import random

from agentchaos.failure_injector import FAILURE_TYPES, inject


def test_no_failure_at_zero_rate():
    rng = random.Random(42)
    normal = {"temp": 21, "condition": "rain"}
    response, error = inject("weather_api", "Tokyo", normal, rng, failure_rate=0.0)
    assert response == normal
    assert error is None


def test_always_fail_at_full_rate():
    rng = random.Random(42)
    normal = {"temp": 21, "condition": "rain"}
    response, error = inject("weather_api", "Tokyo", normal, rng, failure_rate=1.0)
    assert error is not None
    assert error.type in FAILURE_TYPES


def test_failure_rate_approximate():
    """Over many trials, ~20% should fail."""
    normal = {"results": [{"title": "A"}, {"title": "B"}], "total": 2}
    failures = 0
    n = 1000
    rng = random.Random(123)
    for _ in range(n):
        _, error = inject("search", "test", normal, rng, failure_rate=0.2)
        if error is not None:
            failures += 1
    # Allow some variance: expect 150-250 out of 1000
    assert 100 < failures < 350, f"Got {failures} failures out of {n}"


def test_all_failure_types_possible():
    """With enough tries, all failure types should appear."""
    normal = {"temp": 21, "condition": "rain", "results": [1, 2, 3]}
    seen_types = set()
    rng = random.Random(456)
    for _ in range(500):
        _, error = inject("weather_api", "Tokyo", normal, rng, failure_rate=1.0)
        if error:
            seen_types.add(error.type)
    assert seen_types == set(FAILURE_TYPES), f"Missing types: {set(FAILURE_TYPES) - seen_types}"


def test_error_event_has_step_field():
    rng = random.Random(99)
    normal = {"data": "ok"}
    _, error = inject("search", "test", normal, rng, failure_rate=1.0)
    assert error is not None
    assert hasattr(error, "step")
    assert hasattr(error, "type")
