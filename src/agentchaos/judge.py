"""Judge model — LLM-based quality filter for generated trajectories."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from agentchaos.config import Config
from agentchaos.llm import LLMClient
from agentchaos.models import JudgeResult, Trajectory
from agentchaos.recorder import ShardWriter, read_all_shards

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """\
You are a quality judge for AI agent trajectories. Evaluate the following trajectory on three dimensions.

## Trajectory
Task: {task}
Available tools: {tools}

Steps:
{steps}

Errors encountered: {errors}

Final answer: {final_answer}

## Scoring Criteria (0.0 to 1.0 each)

1. **logical_consistency**: Do the agent's thoughts logically lead to its actions? Does the reasoning flow make sense step by step?
2. **tool_usage_correctness**: Did the agent call the right tools with valid parameters? Were tool choices appropriate for the task?
3. **error_recovery_validity**: When errors occurred, was the recovery strategy reasonable? (e.g., trying a different tool or adjusting parameters, not just repeating the same failing call). Score 1.0 if no errors occurred and the trajectory is otherwise sound.

Return ONLY a JSON object with exactly these fields:
{{
    "logical_consistency": <float 0-1>,
    "tool_usage_correctness": <float 0-1>,
    "error_recovery_validity": <float 0-1>,
    "reasoning": "<brief explanation of scores>"
}}
"""


def _format_steps(trajectory: Trajectory) -> str:
    lines = []
    for s in trajectory.trajectory:
        lines.append(f"  Step {s.step}:")
        lines.append(f"    Thought: {s.thought}")
        lines.append(f"    Action: {s.action}")
        lines.append(f"    Input: {json.dumps(s.input) if isinstance(s.input, dict) else s.input}")
        obs = json.dumps(s.observation) if isinstance(s.observation, dict) else str(s.observation)
        lines.append(f"    Observation: {obs[:500]}")
    return "\n".join(lines)


def _format_errors(trajectory: Trajectory) -> str:
    if not trajectory.errors:
        return "None"
    return ", ".join(f"{e.type} at step {e.step}" for e in trajectory.errors)


async def judge_trajectory(
    trajectory: Trajectory,
    llm: LLMClient,
    model: str,
) -> JudgeResult:
    """Score a single trajectory using an LLM judge."""
    prompt = JUDGE_PROMPT.format(
        task=trajectory.task,
        tools=", ".join(trajectory.tools),
        steps=_format_steps(trajectory),
        errors=_format_errors(trajectory),
        final_answer=trajectory.final_answer[:500],
    )

    messages = [{"role": "user", "content": prompt}]
    raw = await llm.complete(messages, model=model, temperature=0.1)

    # Parse JSON from response
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        scores = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            scores = json.loads(text[start:end + 1])
        else:
            logger.error("Failed to parse judge response: %s", text[:200])
            scores = {
                "logical_consistency": 0.0,
                "tool_usage_correctness": 0.0,
                "error_recovery_validity": 0.0,
                "reasoning": f"Parse error: {text[:100]}",
            }

    lc = float(scores.get("logical_consistency", 0))
    tuc = float(scores.get("tool_usage_correctness", 0))
    erv = float(scores.get("error_recovery_validity", 0))
    overall = (lc + tuc + erv) / 3.0

    return JudgeResult(
        trajectory_id=trajectory.id,
        logical_consistency=min(max(lc, 0), 1),
        tool_usage_correctness=min(max(tuc, 0), 1),
        error_recovery_validity=min(max(erv, 0), 1),
        overall_score=min(max(overall, 0), 1),
        passed=overall >= 0.6,
        reasoning=scores.get("reasoning", ""),
    )


async def judge_all(
    input_dir: str | Path,
    output_dir: str | Path,
    config: Config,
    llm: LLMClient,
) -> tuple[int, int]:
    """Judge all trajectories in input_dir, write passing ones to output_dir.

    Returns (passed_count, total_count).
    """
    threshold = config.pipeline.judge_threshold
    model = config.llm.judge_model
    semaphore = asyncio.Semaphore(config.pipeline.concurrency)

    writer = ShardWriter(output_dir, shard_size=config.pipeline.shard_size, prefix="judged")
    total = 0
    passed = 0

    async def _judge_one(traj: Trajectory) -> tuple[Trajectory, JudgeResult]:
        async with semaphore:
            result = await judge_trajectory(traj, llm, model)
            return traj, result

    # Process in batches to avoid loading everything into memory
    batch: list = []
    batch_size = config.pipeline.concurrency * 2

    for traj in read_all_shards(input_dir):
        batch.append(_judge_one(traj))
        if len(batch) >= batch_size:
            results = await asyncio.gather(*batch, return_exceptions=True)
            for r in results:
                total += 1
                if isinstance(r, Exception):
                    logger.error("Judge error: %s", r)
                    continue
                traj_out, judge_result = r
                if judge_result.overall_score >= threshold:
                    writer.write(traj_out)
                    passed += 1
            batch = []
            logger.info("Judged %d trajectories so far (%d passed)", total, passed)

    # Process remaining
    if batch:
        results = await asyncio.gather(*batch, return_exceptions=True)
        for r in results:
            total += 1
            if isinstance(r, Exception):
                logger.error("Judge error: %s", r)
                continue
            traj_out, judge_result = r
            if judge_result.overall_score >= threshold:
                writer.write(traj_out)
                passed += 1

    writer.close()
    logger.info("Judging complete: %d/%d passed (%.1f%%)", passed, total, 100 * passed / max(total, 1))
    return passed, total
