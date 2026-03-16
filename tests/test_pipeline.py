"""Integration tests for pipeline components."""

from agentchaos.config import load_config
from agentchaos.models import Task, Trajectory, Step


def test_config_loads_defaults():
    """Config should load with defaults even without a config file."""
    config = load_config("nonexistent.yaml")
    assert config.pipeline.failure_rate == 0.2
    assert config.pipeline.num_tasks == 50_000
    assert config.llm.agent_model == "gpt-4o"


def test_task_model_validation():
    task = Task(goal="Find weather", tools=["weather_api", "calculator"], category="api_queries")
    assert task.id  # Should have a UUID
    assert task.goal == "Find weather"


def test_trajectory_model_validation():
    traj = Trajectory(
        task="Get stock price",
        tools=["search"],
        trajectory=[
            Step(step=1, thought="search", action="search", input="TSLA stock", observation={"results": []}),
        ],
        final_answer="$214",
    )
    assert traj.id
    assert len(traj.trajectory) == 1
    assert traj.errors == []


def test_trajectory_json_roundtrip():
    traj = Trajectory(
        task="Test task",
        tools=["search", "calculator"],
        trajectory=[
            Step(step=1, thought="think", action="search", input={"query": "test"}, observation={"results": []}),
        ],
        errors=[],
        final_answer="done",
        metadata={"model": "test"},
    )
    json_str = traj.model_dump_json()
    restored = Trajectory.model_validate_json(json_str)
    assert restored.task == traj.task
    assert restored.final_answer == traj.final_answer
    assert restored.metadata == traj.metadata
