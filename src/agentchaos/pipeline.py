"""End-to-end pipeline orchestration — generates tasks, simulates agents, judges, deduplicates."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from agentchaos.agent import run_agent
from agentchaos.config import Config
from agentchaos.dedup import deduplicate
from agentchaos.judge import judge_all
from agentchaos.llm import LLMClient
from agentchaos.models import Task
from agentchaos.recorder import ShardWriter, count_shards
from agentchaos.task_generator import generate_all_tasks, read_tasks

logger = logging.getLogger(__name__)


async def stage_generate(config: Config, llm: LLMClient) -> Path:
    """Stage 1: Generate tasks."""
    tasks_dir = Path(config.paths.tasks_dir)
    _, existing = count_shards(tasks_dir)
    if existing > 0:
        logger.info("Found %d existing tasks, skipping generation", existing)
        return tasks_dir

    logger.info("=== Stage 1: Generating %d tasks ===", config.pipeline.num_tasks)
    await generate_all_tasks(config, llm)
    return tasks_dir


async def stage_simulate(config: Config, llm: LLMClient) -> Path:
    """Stage 2: Run agent simulations on all tasks."""
    tasks_dir = Path(config.paths.tasks_dir)
    traj_dir = Path(config.paths.trajectories_dir)

    _, existing_trajs = count_shards(traj_dir)
    if existing_trajs > 0:
        logger.info("Found %d existing trajectories, skipping simulation", existing_trajs)
        return traj_dir

    tasks = read_tasks(tasks_dir)
    if not tasks:
        raise RuntimeError(f"No tasks found in {tasks_dir}. Run the 'generate' stage first.")

    runs_per_task = config.pipeline.runs_per_task
    total_runs = len(tasks) * runs_per_task
    logger.info("=== Stage 2: Simulating %d runs (%d tasks x %d runs) ===",
                total_runs, len(tasks), runs_per_task)

    semaphore = asyncio.Semaphore(config.pipeline.concurrency)
    writer = ShardWriter(traj_dir, shard_size=config.pipeline.shard_size, prefix="trajectories")
    completed = 0

    async def _run_one(task: Task, run_idx: int) -> None:
        nonlocal completed
        async with semaphore:
            try:
                trajectory = await run_agent(task, run_idx, config, llm)
                writer.write(trajectory)
            except Exception as e:
                logger.error("Agent run failed (task=%s, run=%d): %s", task.id[:8], run_idx, e)
            finally:
                completed += 1
                if completed % 100 == 0:
                    logger.info("Completed %d/%d simulation runs", completed, total_runs)

    # Launch all runs
    coros = []
    for task in tasks:
        for run_idx in range(runs_per_task):
            coros.append(_run_one(task, run_idx))

    await asyncio.gather(*coros)
    writer.close()

    logger.info("Simulation complete: %d trajectories written", writer.total_written)
    return traj_dir


async def stage_judge(config: Config, llm: LLMClient) -> Path:
    """Stage 3: Judge and filter trajectories."""
    traj_dir = Path(config.paths.trajectories_dir)
    judged_dir = Path(config.paths.judged_dir)

    _, existing = count_shards(judged_dir)
    if existing > 0:
        logger.info("Found %d existing judged trajectories, skipping", existing)
        return judged_dir

    logger.info("=== Stage 3: Judging trajectories ===")
    passed, total = await judge_all(traj_dir, judged_dir, config, llm)
    logger.info("Judge results: %d/%d passed (%.1f%%)", passed, total, 100 * passed / max(total, 1))
    return judged_dir


def stage_dedup(config: Config) -> Path:
    """Stage 4: Deduplicate trajectories."""
    judged_dir = Path(config.paths.judged_dir)
    final_dir = Path(config.paths.final_dir)

    _, existing = count_shards(final_dir)
    if existing > 0:
        logger.info("Found %d existing final samples, skipping dedup", existing)
        return final_dir

    logger.info("=== Stage 4: Deduplicating ===")
    kept = deduplicate(
        judged_dir,
        final_dir,
        similarity_threshold=config.pipeline.similarity_threshold,
        shard_size=config.pipeline.shard_size,
    )
    logger.info("Deduplication complete: %d unique samples", kept)
    return final_dir


async def run_pipeline(config: Config, stage: str | None = None) -> None:
    """Run the full pipeline or a single stage."""
    llm = LLMClient(config)

    stages = {
        "generate": lambda: stage_generate(config, llm),
        "simulate": lambda: stage_simulate(config, llm),
        "judge": lambda: stage_judge(config, llm),
    }

    if stage:
        if stage == "dedup":
            stage_dedup(config)
        elif stage in stages:
            await stages[stage]()
        else:
            raise ValueError(f"Unknown stage: {stage}. Choose from: generate, simulate, judge, dedup")
    else:
        # Run all stages sequentially
        await stage_generate(config, llm)
        await stage_simulate(config, llm)
        await stage_judge(config, llm)
        stage_dedup(config)

    logger.info("=== Pipeline complete ===")


def get_stats(config: Config) -> dict[str, tuple[int, int]]:
    """Get counts at each pipeline stage. Returns {stage: (n_shards, n_records)}."""
    return {
        "tasks": count_shards(config.paths.tasks_dir),
        "trajectories": count_shards(config.paths.trajectories_dir),
        "judged": count_shards(config.paths.judged_dir),
        "final": count_shards(config.paths.final_dir),
    }
