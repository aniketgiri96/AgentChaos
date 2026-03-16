# AgentChaos

A large-scale failure-recovery dataset generator for AI agent training. AgentChaos creates realistic training data that captures how AI agents encounter and recover from tool failures — a critical gap in existing agent training datasets that focus primarily on successful trajectories.

## The Problem

Current agent training datasets model only the "happy path":

```
task → correct tool use → correct answer
```

Real-world agents constantly encounter tool failures (API timeouts, malformed responses, rate limits, parameter errors). AgentChaos fills this gap by generating realistic trajectories with failures:

```
task → tool error (timeout, bad JSON, rate limit)
     → retry → wrong parameter
     → correction → partial result
     → final answer
```

**Target output:** 100,000 failure-recovery training samples to improve agent robustness.

## How It Works

AgentChaos runs a 4-stage pipeline:

```
Stage 1: Task Generation       → 50,000 diverse tasks across 6 categories
Stage 2: Agent Simulation      → 4 runs per task = 200,000 trajectories
Stage 3: Quality Judging       → LLM-based filtering ≈ 120,000 passing samples
Stage 4: Deduplication         → Embedding-based dedup ≈ 100,000 final samples
```

### Mock Tools

Six deterministic mock tools that agents interact with:

| Tool | Purpose |
|------|---------|
| `search` | Web search simulation |
| `calculator` | Safe math evaluation |
| `weather_api` | Weather data simulation |
| `database_query` | SQL query simulation |
| `web_scraper` | Web scraping simulation |
| `email_sender` | Email sending simulation |

### Failure Injection

The core innovation — six realistic failure types injected at a configurable rate (default 20%):

| Failure | Effect |
|---------|--------|
| Timeout | Request timed out after N seconds |
| Invalid JSON | Truncated/malformed response |
| Rate Limit | Retry-after response |
| Wrong Parameter | Invalid parameter error |
| Partial Result | Truncated lists or missing fields |
| Wrong Schema | Renamed/altered response keys |

### Quality Filtering

An LLM judge scores each trajectory on three dimensions (0.0–1.0):

- **Logical consistency** — Does reasoning flow logically?
- **Tool usage correctness** — Were tools called appropriately?
- **Error recovery validity** — Were failures handled reasonably?

Trajectories scoring below 0.6 overall are discarded.

### Deduplication

Near-duplicate removal using `sentence-transformers/all-MiniLM-L6-v2` embeddings and FAISS similarity search (threshold: 0.95 cosine similarity).

## Installation

```bash
pip install -e ".[dev]"
```

## Configuration

Copy the environment template and add your API keys:

```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY (and optionally ANTHROPIC_API_KEY)
```

Pipeline parameters are configured in `config.yaml`:

```yaml
llm:
  agent_model: "gpt-4o"
  judge_model: "gpt-4o-mini"
  task_model: "gpt-4o-mini"
  temperature: 0.7

pipeline:
  num_tasks: 50000
  runs_per_task: 4
  max_steps_per_run: 8
  failure_rate: 0.2
  judge_threshold: 0.6
  similarity_threshold: 0.95
  concurrency: 20
```

## Usage

```bash
# Run the full pipeline
agentchaos run --verbose

# Run a specific stage
agentchaos run --stage generate
agentchaos run --stage simulate
agentchaos run --stage judge
agentchaos run --stage dedup

# Check progress / dataset stats
agentchaos stats

# Use a custom config
agentchaos run --config my_config.yaml
```

## Output Format

Each trajectory in the final dataset is a JSONL record:

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "task": "Find current weather in Tokyo and convert to Fahrenheit",
  "tools": ["weather_api", "calculator"],
  "trajectory": [
    {
      "step": 1,
      "thought": "I need to get the current weather in Tokyo",
      "action": "weather_api",
      "input": {"city": "Tokyo"},
      "observation": {"error": "timeout", "message": "Request timed out after 30s"}
    },
    {
      "step": 2,
      "thought": "The API timed out. Let me retry.",
      "action": "weather_api",
      "input": "Tokyo",
      "observation": {"city": "Tokyo", "temp": 18, "condition": "cloudy", "humidity": 65}
    },
    {
      "step": 3,
      "thought": "Convert 18°C to Fahrenheit: C * 9/5 + 32",
      "action": "calculator",
      "input": "18 * 9/5 + 32",
      "observation": {"expression": "18 * 9/5 + 32", "result": 64.4}
    }
  ],
  "errors": [{"type": "timeout", "step": 1, "detail": "Request timed out after 30s"}],
  "final_answer": "Tokyo weather: 18°C (64.4°F), cloudy",
  "metadata": {
    "task_id": "...",
    "run_index": 2,
    "model": "gpt-4o",
    "failure_rate": 0.2,
    "max_steps": 8,
    "actual_steps": 3,
    "num_errors": 1
  }
}
```

## Task Categories

Tasks span six categories to ensure diversity:

- **Search** — e.g., "Find the CEO of OpenAI and their education"
- **Data analysis** — e.g., "Calculate average salaries by department"
- **API queries** — e.g., "Compare weather in Tokyo and London"
- **Web scraping** — e.g., "Extract product prices and find the cheapest"
- **Math reasoning** — e.g., "Compute compound interest over 5 years"
- **Multi-tool workflows** — e.g., "Get weather, convert units, email the result"

## Project Structure

```
AgentChaos/
├── src/agentchaos/
│   ├── config.py             # YAML + env var configuration
│   ├── models.py             # Pydantic data models
│   ├── llm.py                # Async OpenAI client with retries
│   ├── tools.py              # 6 mock tool implementations
│   ├── failure_injector.py   # Failure type injection
│   ├── recorder.py           # JSONL shard writer/reader
│   ├── task_generator.py     # LLM-based task generation
│   ├── agent.py              # ReAct agent loop
│   ├── judge.py              # LLM-based quality scoring
│   ├── dedup.py              # FAISS embedding deduplication
│   ├── pipeline.py           # 4-stage pipeline orchestration
│   └── cli.py                # Click CLI
├── tests/                    # Test suite
├── config.yaml               # Default pipeline configuration
├── .env.example              # API key template
└── pyproject.toml            # Package metadata
```

## Testing

```bash
pytest
```

## Design Decisions

- **Mock tools over real APIs** — Deterministic, reproducible, no external rate limits
- **Failure injection as middleware** — Applied at the dispatch layer, not built into tools
- **JSONL shards** — Efficient for large-scale data with streaming reads
- **Async concurrency** — Semaphore-based parallelism for LLM calls
- **Idempotent pipeline** — Stages can be re-run safely; existing data is skipped

## License

See [pyproject.toml](pyproject.toml) for package metadata.
