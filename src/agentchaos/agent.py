"""Agent simulator — custom ReAct loop that executes tasks using simulated tools."""

from __future__ import annotations

import json
import logging
import random
import re
from typing import Any

from agentchaos.config import Config
from agentchaos.failure_injector import inject
from agentchaos.llm import LLMClient
from agentchaos.models import ErrorEvent, Step, Task, Trajectory
from agentchaos.tools import TOOL_SCHEMAS, dispatch

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an AI agent that solves tasks by using tools. You operate in a loop: think about what to do, call a tool, observe the result, then think again.

Available tools:
{tool_descriptions}

On each turn you MUST respond in EXACTLY one of these two formats:

Format A (use a tool):
THOUGHT: <your reasoning about what to do next>
ACTION: <tool_name>
INPUT: <tool input as JSON>

Format B (finish the task):
THOUGHT: <your reasoning about why you're done>
FINISH: <your final answer>

Rules:
- Always start with THOUGHT
- When you encounter an error, reason about it and try an alternative approach
- If a tool times out or returns an error, try a different tool or retry with different parameters
- Never repeat the exact same failing call — adapt your approach
- Keep your thoughts concise but show your reasoning about errors and recovery
"""


def _build_tool_descriptions() -> str:
    lines = []
    for name, schema in TOOL_SCHEMAS.items():
        lines.append(f"- {name}({schema['parameters']}) -> {schema['returns']}: {schema['description']}")
    return "\n".join(lines)


def _filter_tool_descriptions(tools: list[str]) -> str:
    lines = []
    for name in tools:
        if name in TOOL_SCHEMAS:
            schema = TOOL_SCHEMAS[name]
            lines.append(f"- {name}({schema['parameters']}) -> {schema['returns']}: {schema['description']}")
    return "\n".join(lines)


def _parse_agent_output(text: str) -> dict:
    """Parse the agent's output into thought + action/finish.

    Returns dict with keys:
        - thought: str
        - action: str, input: str|dict  (tool call)
        OR
        - finish: str  (final answer)
    """
    text = text.strip()
    result = {}

    # Extract THOUGHT
    thought_match = re.search(r"THOUGHT:\s*(.+?)(?=\nACTION:|\nFINISH:|\Z)", text, re.DOTALL)
    result["thought"] = thought_match.group(1).strip() if thought_match else text.split("\n")[0]

    # Check for FINISH
    finish_match = re.search(r"FINISH:\s*(.+)", text, re.DOTALL)
    if finish_match:
        result["finish"] = finish_match.group(1).strip()
        return result

    # Check for ACTION + INPUT
    action_match = re.search(r"ACTION:\s*(\S+)", text)
    if action_match:
        result["action"] = action_match.group(1).strip()

        input_match = re.search(r"INPUT:\s*(.+)", text, re.DOTALL)
        if input_match:
            raw_input = input_match.group(1).strip()
            try:
                result["input"] = json.loads(raw_input)
            except json.JSONDecodeError:
                result["input"] = raw_input
        else:
            result["input"] = ""
        return result

    # Fallback: treat the whole response as a finish
    result["finish"] = text
    return result


def _observation_to_str(obs: Any) -> str:
    """Convert an observation to a string for the conversation history."""
    if isinstance(obs, str):
        return obs
    return json.dumps(obs, indent=2)


async def run_agent(
    task: Task,
    run_index: int,
    config: Config,
    llm: LLMClient,
) -> Trajectory:
    """Execute a single agent run for a task, returning the full trajectory."""
    max_steps = config.pipeline.max_steps_per_run
    failure_rate = config.pipeline.failure_rate
    rng = random.Random(hash(task.id + str(run_index)))

    # Build available tool descriptions (only tools listed for this task)
    available_tools = task.tools if task.tools else list(TOOL_SCHEMAS.keys())
    tool_desc = _filter_tool_descriptions(available_tools)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tool_descriptions=tool_desc)},
        {"role": "user", "content": f"Task: {task.goal}"},
    ]

    steps: list[Step] = []
    errors: list[ErrorEvent] = []
    final_answer = ""

    for step_num in range(1, max_steps + 1):
        # Get agent's next action
        raw_output = await llm.complete(messages, model=config.llm.agent_model)
        parsed = _parse_agent_output(raw_output)

        # Handle FINISH
        if "finish" in parsed:
            final_answer = parsed["finish"]
            steps.append(Step(
                step=step_num,
                thought=parsed.get("thought", ""),
                action="FINISH",
                input="",
                observation=final_answer,
            ))
            break

        # Handle tool call
        action = parsed.get("action", "unknown")
        tool_input = parsed.get("input", "")
        thought = parsed.get("thought", "")

        # Execute tool through failure injector
        normal_response = dispatch(action, tool_input)
        response, error_event = inject(
            tool_name=action,
            tool_input=tool_input,
            normal_response=normal_response,
            rng=rng,
            failure_rate=failure_rate,
        )

        if error_event is not None:
            error_event.step = step_num
            errors.append(error_event)

        steps.append(Step(
            step=step_num,
            thought=thought,
            action=action,
            input=tool_input,
            observation=response,
        ))

        # Add to conversation history for next LLM call
        messages.append({"role": "assistant", "content": raw_output})
        messages.append({"role": "user", "content": f"OBSERVATION: {_observation_to_str(response)}"})

    # If we hit max steps without FINISH, use the last observation as the answer
    if not final_answer:
        final_answer = f"[Max steps reached] Last observation: {_observation_to_str(steps[-1].observation) if steps else 'none'}"

    return Trajectory(
        task=task.goal,
        tools=available_tools,
        environment_state=task.environment_state,
        trajectory=steps,
        errors=errors,
        final_answer=final_answer,
        metadata={
            "task_id": task.id,
            "run_index": run_index,
            "model": config.llm.agent_model,
            "failure_rate": failure_rate,
            "max_steps": max_steps,
            "actual_steps": len(steps),
            "num_errors": len(errors),
        },
    )
