# AgentChaos — Detailed Project Breakdown

This document breaks down every component, decision, and rationale from the architecture document (`arc.md`) into actionable detail.

---

## Table of Contents

1. [Project Goal](#project-goal)
2. [Existing Datasets (Do Not Rebuild)](#existing-datasets-do-not-rebuild)
3. [The Gap — What's Missing](#the-gap--whats-missing)
4. [Target Dataset: Agent Failure Recovery + Tool Chaos](#target-dataset-agent-failure-recovery--tool-chaos)
5. [System Architecture](#system-architecture)
6. [Component Details](#component-details)
   - [Task Generator](#1-task-generator)
   - [Tool Environment](#2-tool-environment)
   - [Failure Injector](#3-failure-injector)
   - [Agent Simulator](#4-agent-simulator)
   - [Trajectory Recorder](#5-trajectory-recorder)
   - [Judge Model](#6-judge-model)
7. [Data Pipeline (100k Samples)](#data-pipeline-100k-samples)
8. [Infrastructure Stack](#infrastructure-stack)
9. [Dataset Schema](#dataset-schema)
10. [Why This Matters](#why-this-matters)

---

## Project Goal

Build a **large-scale failure-recovery dataset** for AI agent training. Current agent training datasets almost exclusively contain successful trajectories. Real-world agents encounter tool failures (API timeouts, malformed responses, rate limits, wrong parameters) constantly, and there is no major dataset that captures this.

**The goal is to fill that gap.**

---

## Existing Datasets (Do Not Rebuild)

These already exist. Do not duplicate their work — use them as references or complements.

| Dataset | Focus | Source |
|---------|-------|--------|
| **AgentBench** | Evaluates LLM agents across multiple environments (reasoning, planning, tool use) | [arXiv 2308.03688](https://arxiv.org/abs/2308.03688) |
| **ToolBench** | Tool-calling and API usage; multi-turn instructions with tool invocation sequences | [arXiv 2512.15943](https://arxiv.org/html/2512.15943v2) |
| **ToolHop** | Multi-hop tool usage; ~995 queries across thousands of tools | [arXiv 2501.02506](https://arxiv.org/abs/2501.02506) |
| **WorkBench** | Real business workflows; 26 tools, workplace tasks (email, scheduling, data queries) | [OpenReview](https://openreview.net/forum?id=4HNAwZFDcH) |
| **AgentErrorBench** | Agent failure modes and debugging trajectories | [arXiv 2509.25370](https://arxiv.org/abs/2509.25370) |
| **MCP-Bench** | Multi-step tasks requiring cross-tool coordination and planning | [OpenReview](https://openreview.net/pdf?id=2InRbaYve7) |

**Key takeaway:** These datasets cover task benchmarking, tool usage, and some error analysis — but none provide large-scale *failure-recovery trajectories* for training.

---

## The Gap — What's Missing

### Current datasets model this (the happy path):

```
task → correct tool use → correct answer
```

### Real-world agent execution looks like this:

```
task
 → tool error (timeout, bad JSON, rate limit)
 → retry
 → wrong parameter
 → correction
 → partial result
 → final answer
```

**The gap:** No large-scale dataset captures the messy, error-filled trajectories that real agents produce. Research confirms this — current pipelines mostly train on successful trajectories and rarely expose agents to realistic tool failures ([PALADIN paper, arXiv 2509.25238](https://www.arxiv.org/pdf/2509.25238)).

---

## Target Dataset: Agent Failure Recovery + Tool Chaos

### What each sample contains

| Field | Description |
|-------|-------------|
| `goal` | The task the agent is trying to accomplish |
| `environment_state` | Optional context about the starting state |
| `available_tools` | List of tools the agent can use |
| `trajectory` | Ordered list of thought → action → observation steps |
| `error_event` | What went wrong (timeout, invalid JSON, rate limit, etc.) |
| `recovery_strategy` | How the agent handled the failure (retry, fallback tool, parameter correction) |
| `final_outcome` | The end result — success, partial success, or failure |

### Example sample

```json
{
  "goal": "Get Tesla stock price",
  "tools": ["stock_api", "search"],
  "trajectory": [
    {
      "thought": "call stock api",
      "action": "stock_api",
      "input": {"symbol": "TSLA"},
      "observation": "timeout_error"
    },
    {
      "thought": "retry with backup source",
      "action": "search",
      "input": "Tesla stock price",
      "observation": "$214"
    }
  ],
  "result": "Tesla price $214"
}
```

---

## System Architecture

The system is a **pipeline of 6 components** that run sequentially:

```
Task Creator
     │
     ▼
Agent Simulator
     │
     ▼
Tool Environment (simulated APIs)
     │
     ▼
Failure Injector (injects errors randomly)
     │
     ▼
Judge LLM (filters bad samples)
     │
     ▼
Dataset Builder (saves valid trajectories)
```

**Important:** This cannot be built with a single LLM prompt. It requires a simulation environment where an agent actually executes tasks, encounters injected failures, and recovers (or doesn't).

---

## Component Details

### 1. Task Generator

**Purpose:** Produce realistic tasks that require 2–5 tool calls.

**Task categories:**

| Category | Example |
|----------|---------|
| Search tasks | "Find the CEO of OpenAI" |
| Data analysis | "Calculate average revenue from Q3 data" |
| API queries | "Get weather for Tokyo" |
| Web scraping | "Extract product prices from URL" |
| Math reasoning | "Compute compound interest for 5 years at 7%" |
| Multi-tool workflows | "Find stock price, convert to EUR, email result" |

**Generation approach:** Use an LLM with the prompt: *"Generate realistic automation tasks requiring 2-5 tool calls."*

**Output:** A list of task objects, each with a goal string and suggested tool set.

---

### 2. Tool Environment

**Purpose:** Simulate the tools agents call. These are not real APIs — they are deterministic mock functions that return structured responses.

**Tools to simulate:**

| Tool | Input | Output |
|------|-------|--------|
| `search(query)` | search string | list of results |
| `calculator(expression)` | math expression | numeric result |
| `weather_api(city)` | city name | `{"temp": 21, "condition": "rain"}` |
| `database_query(sql)` | SQL string | rows of data |
| `web_scraper(url)` | URL | extracted content |
| `email_sender(to, body)` | recipient + body | success/failure status |

**Implementation pattern:**

```python
def weather_api(city):
    return {"temp": 21, "condition": "rain"}
```

Each tool must return a consistent schema so the agent can parse it.

---

### 3. Failure Injector

**Purpose:** Randomly inject errors into tool responses. This is the **core innovation** of the project.

**Failure types to inject:**

| Failure Type | Description | Example Response |
|-------------|-------------|-----------------|
| Timeout | Tool doesn't respond in time | `{"error": "timeout"}` |
| Invalid JSON | Malformed response | `{temp: 21` (broken JSON) |
| Rate limit | Too many requests | `{"error": "rate_limit", "retry_after": 30}` |
| Wrong parameter | Agent sent bad input | `{"error": "invalid_parameter", "detail": "unknown symbol"}` |
| Partial result | Incomplete data returned | `{"results": [...], "truncated": true}` |
| Wrong schema | Response structure changed | `{"temperature": 21}` instead of `{"temp": 21}` |

**Implementation pattern:**

```python
import random

def inject_failure(normal_response):
    if random.random() < 0.2:  # 20% failure rate
        failure = random.choice(["timeout", "invalid_json", "rate_limit", ...])
        return {"error": failure}
    return normal_response
```

**Key design decisions:**
- Failure rate should be configurable (default ~20%)
- Multiple failure types per trajectory should be possible
- Failures should be realistic (not random garbage)

---

### 4. Agent Simulator

**Purpose:** Run a ReAct-style agent loop that processes tasks using the simulated tools.

**Agent loop:**

```
1. THOUGHT  — reason about what to do next
2. ACTION   — choose a tool and parameters
3. EXECUTE  — call the tool (through failure injector)
4. OBSERVE  — read the tool response
5. REPEAT   — until task is done or max steps reached
```

**Framework options:**

| Framework | Pros | Cons |
|-----------|------|------|
| **LangGraph** | Native state management, good for complex flows | Heavier setup |
| **AutoGen** | Multi-agent support, built-in conversation patterns | More opinionated |
| **CrewAI** | Role-based agents, simple API | Less flexible |
| **Custom ReAct** | Full control, lightweight | Must build everything |

**Recommendation from arc.md:** Any of these work. Choose based on team familiarity.

---

### 5. Trajectory Recorder

**Purpose:** Capture every step of the agent's execution into a structured format.

**What to record per trajectory:**

```json
{
  "task": "Find weather in Tokyo and convert temp to Fahrenheit",
  "tools": ["weather_api", "calculator"],
  "steps": [
    {
      "step": 1,
      "thought": "First get the weather data",
      "action": "weather_api",
      "input": {"city": "Tokyo"},
      "observation": {"temp": 21, "condition": "rain"}
    },
    {
      "step": 2,
      "thought": "Convert 21°C to Fahrenheit",
      "action": "calculator",
      "input": {"expression": "21 * 9/5 + 32"},
      "observation": 69.8
    }
  ],
  "errors": [],
  "final_answer": "Tokyo: 69.8°F, rain"
}
```

**Must capture:**
- Every thought/reasoning step
- Every tool call with exact inputs
- Every observation (including errors)
- All errors with their type and which step they occurred at
- The final answer

---

### 6. Judge Model

**Purpose:** Filter out bad/invalid samples before they enter the dataset.

**Validation checks:**

| Check | What it verifies |
|-------|-----------------|
| **Logical consistency** | Does the reasoning flow make sense? Did the agent's thoughts logically lead to its actions? |
| **Tool usage correctness** | Did the agent call the right tools with valid parameters? |
| **Error recovery validity** | When an error occurred, was the recovery strategy reasonable? (e.g., retrying with a different tool, not just repeating the same failing call) |

**Implementation:** Use an LLM (can be the same model or a cheaper one) to score each trajectory on these criteria. Discard samples below a quality threshold.

---

## Data Pipeline (100k Samples)

The pipeline to reach the 100k sample target:

| Stage | Input | Output | Notes |
|-------|-------|--------|-------|
| Task generation | Prompts | ~50k tasks | Generate diverse tasks across all categories |
| Agent simulation | 50k tasks | ~200k trajectories | Run each task ~4 times with different failure injections |
| Judge filtering | 200k trajectories | ~120k valid | Remove logically broken or low-quality samples |
| Deduplication | 120k valid | ~100k final | Use embedding similarity (FAISS) to remove near-duplicates |

**Why 4x multiplication:** Each task gets run multiple times with different random failure injections, producing varied trajectories for the same goal.

---

## Infrastructure Stack

| Component | Recommended Tool | Purpose |
|-----------|-----------------|---------|
| **Orchestration** | Python + Ray or Prefect | Manage parallel task execution and pipeline stages |
| **Agent framework** | LangGraph or AutoGen | Run the agent simulation loop |
| **Storage** | JSONL shards | Store trajectories as line-delimited JSON files |
| **Deduplication** | FAISS | Compute embedding similarity to remove near-duplicates |
| **Dataset publishing** | HuggingFace Datasets | Package and distribute the final dataset |

---

## Dataset Schema

Final schema for each sample in the dataset:

```json
{
  "id": "uuid",
  "task": "string — the goal description",
  "tools": ["search", "calculator"],
  "environment_state": "optional — starting context",
  "trajectory": [
    {
      "step": 1,
      "thought": "string — agent reasoning",
      "action": "search",
      "input": "string or object — tool input",
      "observation": "string or object — tool response"
    }
  ],
  "errors": [
    {
      "type": "timeout",
      "step": 1
    }
  ],
  "final_answer": "string"
}
```

**Field definitions:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string (UUID) | Yes | Unique identifier for the sample |
| `task` | string | Yes | Natural language description of the goal |
| `tools` | array of strings | Yes | Tools available for this task |
| `environment_state` | string | No | Optional starting context or preconditions |
| `trajectory` | array of step objects | Yes | Ordered list of agent actions |
| `trajectory[].step` | integer | Yes | Step number (1-indexed) |
| `trajectory[].thought` | string | Yes | Agent's reasoning at this step |
| `trajectory[].action` | string | Yes | Tool name called |
| `trajectory[].input` | string or object | Yes | Arguments passed to the tool |
| `trajectory[].observation` | string or object | Yes | Tool response (including errors) |
| `errors` | array of error objects | Yes | List of errors encountered (can be empty) |
| `errors[].type` | string | Yes | Error category (timeout, rate_limit, etc.) |
| `errors[].step` | integer | Yes | Which step the error occurred at |
| `final_answer` | string | Yes | The agent's final output |

---

## Why This Matters

- **Real agents fail constantly.** Even GPT-4 agents completed only ~43% of tasks in the WorkBench workplace benchmark ([source](https://eprints.gla.ac.uk/329746/2/329746.pdf)).
- **Training data shapes behavior.** Agents trained only on happy-path data don't learn how to recover from failures.
- **This dataset is hard to build** — which is exactly why it doesn't exist yet. It requires simulation infrastructure, not just prompt engineering.
- **The market needs it.** Agent companies need failure-recovery training data. Easy datasets (QA, chat, code, summaries) are already oversaturated.

---

## References

1. AgentBench — [arXiv 2308.03688](https://arxiv.org/abs/2308.03688)
2. ToolBench — [arXiv 2512.15943](https://arxiv.org/html/2512.15943v2)
3. ToolHop — [arXiv 2501.02506](https://arxiv.org/abs/2501.02506)
4. WorkBench — [OpenReview](https://openreview.net/forum?id=4HNAwZFDcH)
5. AgentErrorBench — [arXiv 2509.25370](https://arxiv.org/abs/2509.25370)
6. MCP-Bench — [OpenReview](https://openreview.net/pdf?id=2InRbaYve7)
7. PALADIN — [arXiv 2509.25238](https://www.arxiv.org/pdf/2509.25238)
8. WorkBench evaluation — [Glasgow ePrints](https://eprints.gla.ac.uk/329746/2/329746.pdf)
