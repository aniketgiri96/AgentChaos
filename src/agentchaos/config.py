"""Configuration loader — reads config.yaml with env-var overrides for secrets."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    agent_model: str = "gpt-4o"
    judge_model: str = "gpt-4o-mini"
    task_model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 1024


class PipelineConfig(BaseModel):
    num_tasks: int = 50_000
    runs_per_task: int = 4
    max_steps_per_run: int = 8
    failure_rate: float = 0.2
    judge_threshold: float = 0.6
    similarity_threshold: float = 0.95
    concurrency: int = 20
    shard_size: int = 10_000
    task_batch_size: int = 20


class PathsConfig(BaseModel):
    data_dir: str = "data"
    tasks_dir: str = "data/tasks"
    trajectories_dir: str = "data/trajectories"
    judged_dir: str = "data/judged"
    final_dir: str = "data/final"


class Config(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    openai_api_key: str = ""
    anthropic_api_key: str = ""


def load_config(config_path: str | Path = "config.yaml") -> Config:
    """Load config from YAML file, then overlay environment variables for secrets."""
    path = Path(config_path)
    data: dict = {}
    if path.exists():
        with open(path) as f:
            data = yaml.safe_load(f) or {}

    config = Config(**data)

    # API keys come from environment only
    config.openai_api_key = os.environ.get("OPENAI_API_KEY", "")
    config.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    # Ensure output directories exist
    for dir_field in (config.paths.tasks_dir, config.paths.trajectories_dir,
                      config.paths.judged_dir, config.paths.final_dir):
        Path(dir_field).mkdir(parents=True, exist_ok=True)

    return config
