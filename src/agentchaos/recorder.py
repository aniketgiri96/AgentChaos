"""Trajectory recorder — JSONL shard writer/reader for pipeline stages."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterator

from agentchaos.models import Trajectory


class ShardWriter:
    """Writes Trajectory objects to JSONL files with automatic shard rotation."""

    def __init__(self, output_dir: str | Path, shard_size: int = 10_000, prefix: str = "shard") -> None:
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._shard_size = shard_size
        self._prefix = prefix
        self._lock = threading.Lock()
        self._current_shard = 0
        self._current_count = 0
        self._file = None
        self._total_written = 0
        self._open_next_shard()

    def _open_next_shard(self) -> None:
        if self._file is not None:
            self._file.close()
        self._current_shard += 1
        path = self._dir / f"{self._prefix}_{self._current_shard:06d}.jsonl"
        self._file = open(path, "a")
        self._current_count = 0

    def write(self, trajectory: Trajectory) -> None:
        """Write a single trajectory to the current shard."""
        with self._lock:
            if self._current_count >= self._shard_size:
                self._open_next_shard()
            self._file.write(trajectory.model_dump_json() + "\n")
            self._file.flush()
            self._current_count += 1
            self._total_written += 1

    @property
    def total_written(self) -> int:
        return self._total_written

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def read_trajectories(path: str | Path) -> Iterator[Trajectory]:
    """Stream trajectories from a single JSONL file."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield Trajectory.model_validate_json(line)


def read_all_shards(directory: str | Path) -> Iterator[Trajectory]:
    """Stream trajectories from all JSONL shards in a directory, sorted by name."""
    dir_path = Path(directory)
    for shard_file in sorted(dir_path.glob("*.jsonl")):
        yield from read_trajectories(shard_file)


def count_shards(directory: str | Path) -> tuple[int, int]:
    """Count number of shards and total records in a directory."""
    dir_path = Path(directory)
    n_shards = 0
    n_records = 0
    for shard_file in sorted(dir_path.glob("*.jsonl")):
        n_shards += 1
        with open(shard_file) as f:
            n_records += sum(1 for line in f if line.strip())
    return n_shards, n_records
