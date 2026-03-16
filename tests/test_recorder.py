"""Tests for the trajectory recorder."""

import tempfile
from pathlib import Path

from agentchaos.models import Step, Trajectory
from agentchaos.recorder import ShardWriter, count_shards, read_all_shards, read_trajectories


def _make_trajectory(task: str = "test task") -> Trajectory:
    return Trajectory(
        task=task,
        tools=["search", "calculator"],
        trajectory=[
            Step(step=1, thought="search for info", action="search", input="test", observation={"results": []}),
            Step(step=2, thought="done", action="FINISH", input="", observation="answer"),
        ],
        errors=[],
        final_answer="test answer",
    )


def test_shard_writer_writes_and_reads(tmp_path):
    writer = ShardWriter(tmp_path, shard_size=5, prefix="test")
    trajs = [_make_trajectory(f"task {i}") for i in range(3)]
    for t in trajs:
        writer.write(t)
    writer.close()

    assert writer.total_written == 3

    read_back = list(read_all_shards(tmp_path))
    assert len(read_back) == 3
    assert read_back[0].task == "task 0"
    assert read_back[2].task == "task 2"


def test_shard_rotation(tmp_path):
    writer = ShardWriter(tmp_path, shard_size=3, prefix="rot")
    for i in range(7):
        writer.write(_make_trajectory(f"task {i}"))
    writer.close()

    shards = sorted(tmp_path.glob("*.jsonl"))
    assert len(shards) == 3  # 3 + 3 + 1

    n_shards, n_records = count_shards(tmp_path)
    assert n_shards == 3
    assert n_records == 7


def test_roundtrip_preserves_data(tmp_path):
    original = _make_trajectory("roundtrip test")
    original.errors = []
    original.metadata = {"model": "gpt-4o", "run_index": 2}

    writer = ShardWriter(tmp_path, shard_size=100)
    writer.write(original)
    writer.close()

    read_back = list(read_all_shards(tmp_path))[0]
    assert read_back.task == original.task
    assert read_back.tools == original.tools
    assert read_back.final_answer == original.final_answer
    assert len(read_back.trajectory) == len(original.trajectory)
    assert read_back.metadata == original.metadata
