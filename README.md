# varia-common

Shared objects of **Varia**, a project that trains small open models (Qwen, 1.7B then 4B) to do the
job of an FP&A analyst: explain why a KPI deviates from its budget by investigating a data
warehouse, with reinforcement learning inside a real agent harness.

This repo is the contract between all the other repos. It holds:

- the **cause taxonomy** (`taxonomy.py`): business, data and control causes;
- the **three task graphs** (`graphs.py`): causal driver DAG, warehouse schema graph, KPI lineage;
- the **task format** (`task.py`): what the agent sees (`TaskSpec`) and the hidden ground truth
  (`GoldAnswer`);
- the **answer format** (`answer.py`): the JSON the agent submits;
- **episode traces** (`episode.py`): turns, tool calls, exact tokens, reward, used for SFT and RL;
- the **reward function** (`scoring.py`), shared by training and evaluation;
- JSON Schema export (`schemas.py`) so that `varia-front` can generate TypeScript types.

The full project specification lives in [`docs/SPEC.md`](docs/SPEC.md) (in French).

## The Varia repos

| Repo | Role |
| --- | --- |
| [varia-common](https://github.com/aurelSteve77/varia-common) | Shared models, taxonomy, reward, specification |
| [varia-ingest](https://github.com/aurelSteve77/varia-ingest) | Download and scrape public data (Olist, Online Retail II, SEC EDGAR, OFGL, ECB) |
| [varia-env](https://github.com/aurelSteve77/varia-env) | Environment generator: graphs, planted causes, validation, varia-bench export |
| [varia-harness](https://github.com/aurelSteve77/varia-harness) | LangGraph agent, MCP tool server, token-logging proxy |
| [varia-linker](https://github.com/aurelSteve77/varia-linker) | Graph-aware schema linker (small encoder + message passing) |
| [varia-train](https://github.com/aurelSteve77/varia-train) | SFT and GRPO training (TRL, LoRA) on Hugging Face Jobs |
| [varia-eval](https://github.com/aurelSteve77/varia-eval) | Benchmark runner, baselines, metrics, ablations |
| [varia-front](https://github.com/aurelSteve77/varia-front) | Next.js demo: watch the agent investigate a variance |

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups
uv run pytest
```

Other repos depend on this one through a git source:

```toml
[tool.uv.sources]
varia-common = { git = "https://github.com/aurelSteve77/varia-common", branch = "main" }
```

To work on `varia-common` and another repo at the same time, keep both clones side by side and
layer the local copy on top of the locked one:

```bash
cd ../varia-env
uv run --with-editable ../varia-common pytest
```

## Quick tour

```python
from varia_common import AgentAnswer, CauseClaim, Verdict, compute_reward

answer = AgentAnswer(
    verdict=Verdict.BUSINESS,
    cause=CauseClaim(node="price", segment={"region": "South"}),
    impact_eur=-1_240_000,
    evidence=("fct_sales.net_amount", "dim_region.region_name", "dag:price/South"),
    explanation="Average price of line B fell 9% in the South, volumes stable.",
)
reward = compute_reward(answer, gold, consulted=episode.consulted_evidence(), n_tool_calls=7)
```

The reward is

```text
R = 0.5·C + 0.2·I + C·(0.2·E + 0.1·T) − 0.2·F
```

where C is a correct cause (verdict, driver node and segment), I the impact accuracy, E the
coverage of the gold evidence path, T tool efficiency and F a format error. Evidence and
efficiency only count when the cause is right.

Export JSON Schemas for the front end:

```bash
uv run varia-common export-schemas ../varia-front/schemas
```

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run mypy src
uv run pytest
```

## License

MIT
