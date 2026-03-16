"""Task generator — uses an LLM to produce diverse tasks requiring multi-tool use."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from agentchaos.config import Config
from agentchaos.llm import LLMClient
from agentchaos.models import Task
from agentchaos.recorder import ShardWriter
from agentchaos.tools import TOOL_SCHEMAS

logger = logging.getLogger(__name__)

CATEGORIES = [
    "search_tasks",
    "data_analysis",
    "api_queries",
    "web_scraping",
    "math_reasoning",
    "multi_tool_workflows",
]

SYSTEM_PROMPT = """\
You are a task generator for an AI agent benchmark. Generate realistic automation tasks that require 2-5 tool calls to complete.

Available tools:
{tool_descriptions}

Task categories and examples:
- search_tasks: "Find the CEO of OpenAI and their educational background"
- data_analysis: "Query employee salaries and calculate the average for the Engineering department"
- api_queries: "Get the current weather in Tokyo and London, compare temperatures"
- web_scraping: "Extract product prices from an e-commerce page and find the cheapest item"
- math_reasoning: "Compute compound interest for $10,000 at 7% annual rate over 5 years"
- multi_tool_workflows: "Find the current weather in Paris, convert the temperature to Fahrenheit, and email the result to user@example.com"

Rules:
- Each task must require at least 2 different tools
- Tasks should be specific and unambiguous
- Tasks should have clear success criteria
- Vary the complexity and tool combinations
- Return ONLY a JSON array of task objects, no other text

Each task object must have:
- "goal": string describing what to accomplish
- "tools": array of tool names needed (2-5 tools)
- "category": one of the category names above
"""

USER_PROMPT = """\
Generate exactly {count} tasks in the "{category}" category.

Return a JSON array:
[{{"goal": "...", "tools": ["tool1", "tool2"], "category": "{category}"}}]
"""


def _build_tool_descriptions() -> str:
    lines = []
    for name, schema in TOOL_SCHEMAS.items():
        lines.append(f"- {name}: {schema['description']} | params: {schema['parameters']} | returns: {schema['returns']}")
    return "\n".join(lines)


async def generate_task_batch(
    category: str,
    count: int,
    llm: LLMClient,
    model: str,
) -> list[Task]:
    """Generate a batch of tasks for a given category."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tool_descriptions=_build_tool_descriptions())},
        {"role": "user", "content": USER_PROMPT.format(count=count, category=category)},
    ]

    raw = await llm.complete(messages, model=model)

    # Parse JSON array from response (handle markdown code blocks)
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        # Try to find a JSON array in the response
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            items = json.loads(text[start:end + 1])
        else:
            logger.error("Failed to parse task batch: %s", text[:200])
            return []

    tasks = []
    for item in items:
        if isinstance(item, dict) and "goal" in item:
            tasks.append(Task(
                goal=item["goal"],
                tools=item.get("tools", []),
                category=item.get("category", category),
            ))
    return tasks


async def generate_all_tasks(config: Config, llm: LLMClient) -> Path:
    """Generate all tasks across all categories and write to JSONL shards."""
    output_dir = Path(config.paths.tasks_dir)
    total_needed = config.pipeline.num_tasks
    per_category = total_needed // len(CATEGORIES)
    batch_size = config.pipeline.task_batch_size
    model = config.llm.task_model
    semaphore = asyncio.Semaphore(config.pipeline.concurrency)

    seen_goals: set[str] = set()

    writer = ShardWriter(output_dir, shard_size=config.pipeline.shard_size, prefix="tasks")

    async def _gen_batch(category: str, count: int) -> list[Task]:
        async with semaphore:
            return await generate_task_batch(category, count, llm, model)

    # Build all batch coroutines
    coros = []
    for category in CATEGORIES:
        remaining = per_category
        while remaining > 0:
            batch = min(batch_size, remaining)
            coros.append(_gen_batch(category, batch))
            remaining -= batch

    logger.info("Generating %d tasks across %d categories (%d batches)...",
                total_needed, len(CATEGORIES), len(coros))

    results = await asyncio.gather(*coros, return_exceptions=True)

    for result in results:
        if isinstance(result, Exception):
            logger.error("Batch failed: %s", result)
            continue
        for task in result:
            # Deduplicate by goal
            if task.goal not in seen_goals:
                seen_goals.add(task.goal)
                writer.write_as_task(task) if hasattr(writer, 'write_as_task') else None
                # Write task as a Trajectory-compatible line (or raw JSON)
                with open(output_dir / "_tasks_raw.jsonl", "a") as f:
                    f.write(task.model_dump_json() + "\n")

    writer.close()
    logger.info("Generated %d unique tasks", len(seen_goals))
    return output_dir


def write_tasks(tasks: list[Task], output_dir: str | Path) -> Path:
    """Write a list of tasks to a JSONL file."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    outfile = path / "tasks.jsonl"
    with open(outfile, "w") as f:
        for task in tasks:
            f.write(task.model_dump_json() + "\n")
    return outfile


def read_tasks(path: str | Path) -> list[Task]:
    """Read tasks from a JSONL file."""
    tasks = []
    p = Path(path)
    # Read from a single file or all .jsonl files in a directory
    if p.is_file():
        files = [p]
    else:
        files = sorted(p.glob("*.jsonl"))

    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    tasks.append(Task.model_validate_json(line))
    return tasks
