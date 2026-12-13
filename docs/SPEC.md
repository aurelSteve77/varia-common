# Spec — Varia: a variance-analysis agent on graphs

> Version 0.1 · December 13, 2026 · Steve Aurel. Reference document of the Varia project; it is
> authoritative for every repo.

## Summary

Varia trains a small open model (Qwen3.5-2B, then Qwen3.5-4B) to do the job of an FP&A analyst: explain why a
KPI deviates from its budget by investigating a data warehouse. The training environment is
generated automatically with an exactly known ground truth: a cause is planted in the data and the
agent has to find it.

The project rests on three graphs: the **causal driver graph** (where the cause hides), the
**schema graph** (where the data lives) and the **lineage graph** (how the KPI is computed). It
follows Hugging Face's *harness adapters* recipe: a LoRA trained with GRPO inside the agent
harness.

**Pitch**: "A 4B model, trained for less than €200 of compute, explains budget variances better
than a frontier model, with fewer tokens, and without the data ever leaving the company."

**Goals**

- Publish an open environment generator and a benchmark (varia-bench).
- Train a 30-150M graph-aware schema linker that beats text-only baselines on large schemas.
- Train an SLM agent that clearly outperforms its base model and approaches a frontier model on
  varia-bench.
- Turn it into a workshop paper, 5 articles and a public demo.

**Non-goals**

- No real company data, and no data from any employer.
- No long-form report generation: the output is a verifiable JSON answer plus a short explanation.
- No forecasting: Varia explains a past variance, it does not predict the future.

**Positioning**: DataTrace (November 2026) evaluates agents that localise the root cause of data
system failures, using controlled fault injection. Varia differs on three points: **business**
causes on top of data causes, an RL **training** environment rather than only a benchmark, and a
study of what the **graph structure** brings (graph-aware linker, reward on the evidence path).

**Decisions (December 13, 2026)**

| Topic | Decision |
| --- | --- |
| Models | Qwen3.5-2B then Qwen3.5-4B, the latest small Qwen generation (February 2026) |
| Data | Grounded in real public data, downloaded and scraped; synthetic data is only used to plant causes and vary schemas |
| SFT question | The project explicitly measures whether SFT before RL helps, and with which data |
| Harness | Built on LangGraph (LangChain), tools exposed through an MCP server |
| Causal graph | Exposed to the agent through the `driver_tree` tool, at first |
| Frontier baseline | API budget set after measuring 20 tasks |
| DataTrace | No direct comparison: cited and positioned against |

## Architecture

```mermaid
flowchart LR
    subgraph G[Generator · varia-env]
        D[Causal driver graph]
        S[Warehouse schema · FKs]
        L[KPI lineage]
        C[Planted cause + evidence]
    end
    P[(Public data<br/>varia-ingest)] --> G
    G --> T[Task<br/>DuckDB warehouse · question<br/>hidden truth and evidence path]
    G -- free labels --> K[Schema linker<br/>varia-linker]
    T --> A[Qwen agent · LangGraph<br/>varia-harness]
    K -- search_schema tool --> A
    A -- trajectory --> R[Reward<br/>varia-common.scoring]
    R -- GRPO / SFT --> TR[varia-train]
    TR -- updated LoRA --> A
    A --> E[varia-eval]
    A --> F[Demo · varia-front]
```

The generator is the centrepiece: one draw produces the task, the hidden ground truth used by the
reward, and the labels that train the schema linker. The agent, trained on Hugging Face Jobs, uses
the linker as one tool among others.

## Public data and scraping

Principle: **real data at the bottom, synthetic only on top**. Transactions, schemas,
seasonality, prices, exchange rates and calendars come from public data. The generator only adds
the budget and the planted cause, so tasks look like real analyses, with the natural noise of real
data.

### Sources

| Source | What Varia takes from it | Access | License and constraints |
| --- | --- | --- | --- |
| [Olist, Brazilian e-commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | About 100,000 real orders from 2016 to 2018, across 8-9 related tables (customers, sellers, products, payments, reviews): a real relational schema and a real sales base | Kaggle download | CC BY-NC-SA 4.0: non-commercial use only, so never inside a paid product |
| [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | Transactions of a UK retailer with prices, quantities and countries: real price, volume and mix effects | Download | License to confirm on the page (CC BY expected) |
| [BIRD](https://bird-bench.github.io) and [Spider 2.0](https://spider2-sql.github.io) | Real schema skeletons, some very large, and schema-linking labels derived from the reference queries | Download | Academic licenses to check |
| [SEC EDGAR XBRL API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | Real quarterly figures of US listed companies (revenue, segments), and MD&A texts where management explains the changes | Free JSON API, no key | A User-Agent with a contact is mandatory, at most 10 requests per second |
| [French local authority accounts (OFGL)](https://www.data.gouv.fr/datasets/comptes-consolides-des-communes-2018-2025) | Real accounts of communes, groupings, departments and regions over several years, by financial aggregate | Download and data.gouv.fr tabular API | Licence Ouverte; check whether voted budgets are published next to the accounts |
| ECB exchange rates | Real FX shocks for the "FX effect" causes | ECB Data Portal API | Public data |
| Price indices (INSEE, Eurostat) | Real inflation by category to calibrate price effects | API | Public data |
| Real calendars | Public holidays and Easter dates by country (`holidays` library) | Python package | Open source |

### Method

1. **Ingestion** (the data engineering side of the project): download and scraping scripts that
   respect limits (User-Agent, rate limiting, cache), Parquet storage, loading into DuckDB,
   versioned extracts. Spark or Polars for large volumes (full XBRL archives).
2. **Calibration**: seasonality, price elasticity, product mix, customer churn and noise levels
   are measured on the real data. The generator draws its parameters from these distributions
   instead of inventing them.
3. **Budget**: in v0, each segment's budget equals its unperturbed actuals within a controlled
   noise (σ = 2% by default, set by the `signal_to_noise` knob), as if built by a good planning
   team. A seasonal-naive budget (same month last year, growth-adjusted) is implemented but kept
   for harder levels: measured on Olist, it carries a global bias of −17% to −60% because of the
   marketplace's 2017 growth, which would drown any planted cause.
4. **Two generation modes**:
   - *Real + perturbation*: take a real base (Olist, Online Retail), compute the budget, then
     plant the cause in the actuals.
   - *Calibrated synthetic*: to vary schema size and shape, dress BIRD and Spider 2.0 skeletons
     with data drawn from the calibrated distributions.

### Real split: varia-real (evaluation only)

A small set of 100 to 150 tasks where the cause is real and documented. This is the "even more
practical" variant of the problem:

- **Listed companies**: explain the year-on-year change in a segment's revenue from XBRL data.
  The reference answer is management's explanation in the MD&A ("decrease driven by foreign
  exchange", "higher volumes in Asia"), hand-labelled with a cause family and a segment.
- **Real FX episodes**: periods of large currency moves applied to real sales in that currency.

Scoring uses structured labels (cause family + segment), without an LLM judge when possible. This
split shows whether an agent trained on planted causes transfers to real-world causes.

## Environment generator (varia-env)

Each task comes from one controlled random draw: a company, its three graphs, its data, a planted
cause and the reference truth. A fixed seed makes each task reproducible.

### The three graphs

1. **Causal driver graph.** A DAG that decomposes the KPI: revenue = Σ (volume × price × FX) by
   region, product, channel and customer segment. Depth of 2 to 6 levels. The planted cause is a
   node, possibly restricted to a segment.
2. **Schema graph.** A star or snowflake warehouse: fact tables (sales, budget, returns),
   dimensions (product, customer, region, calendar, currency), foreign keys. Decoy tables,
   duplicated columns and obfuscated names are added (`amt_net_eur_v2`, `dim_geo_lvl3`). Size from
   10 to 500 tables. Realistic option: start from public schema skeletons (BIRD, Spider 2.0).
3. **Lineage graph.** The dashboard KPI is computed through a chain of intermediate tables
   (staging, currency conversion, aggregations), described as dbt-like models. Data causes are
   planted here.

### Cause taxonomy

| Family | Cause | Example signature in the data |
| --- | --- | --- |
| Business | Price effect | Average price down in one region, volumes stable |
| Business | Volume effect | Volumes down in one channel |
| Business | Mix effect | Shift towards low-price products, total volume stable |
| Business | Segment churn | Customers of one specific segment disappear |
| Business | FX effect | Sales in local currency stable, revenue in euros down |
| Business | Shifted seasonality | Easter in April instead of March compared with the budget |
| Business | Cannibalisation | A new product takes volume from an older one |
| Data | Duplicating join | Duplicates after a join on a non-unique dimension key |
| Data | Double FX conversion | Rate applied twice in the lineage |
| Data | Missing filter | Test accounts included in revenue |
| Data | Late-arriving data | Last days of the month missing |
| Data | Unit change | One source switches from € to k€ |
| Control | No anomaly | Variance within statistical noise: the right answer is "nothing abnormal" |

Control tasks (about 10%) are essential: they stop the agent from inventing a cause at all costs
and measure its false-alarm rate.

### Difficulty knobs

| Knob | Range | Effect |
| --- | --- | --- |
| Schema size | 10 → 500 tables | Load on schema linking |
| Name obfuscation | Level 0 to 3 | From clear names to opaque codes |
| Simultaneous causes | 1 to 3 | Contributions must be separated |
| Distractors | 0 to 5 | False leads correlated with the KPI |
| Signal-to-noise ratio | High → low | Clear or subtle variances |
| DAG and lineage depth | 2 to 6 | Length of the evidence path |

### Task validation

Adapted from the checks of the Hugging Face post:

- **Oracle**: the reference query finds the exact cause and impact.
- **Do-nothing floor**: an empty answer gets no reward.
- **Canary**: a plausible random answer is rejected.
- **Wrong answer**: a neighbouring cause (right node, wrong segment) is rejected.
- **Replay**: same seed, same task, bit for bit.
- **Identifiability**: the planted cause explains at least 70% of the variance and stands out from
  the distractors (thresholds to calibrate).

### Task format

- `warehouse.duckdb`: the database, read-only.
- `task.json`: the visible question ("March revenue is 7.2% below budget. Explain the
  variance."), the period, the KPI.
- `gold.json` (hidden): cause family and node, segment, impact in euros, evidence path (tables,
  columns, DAG nodes), oracle query.
- `graphs.json`: causal DAG, schema and lineage, exposed to the agent through tools.

## Agent harness and tools

The harness is built on **LangGraph** and used unchanged for training, evaluation and the demo.
This is the core principle of harness adapters: do not train in a loop rewritten for the occasion,
but in the framework a real team would use.

**Harness architecture**

- **LangGraph graph**: a tool-calling agent (model node, tool node, stop condition on `submit` or
  on the budget), first with LangChain's prebuilt agent, then a custom graph if needed (for
  instance a verification node before `submit`).
- **Tools through an MCP server**: the tools below are exposed by a Python MCP server and loaded
  into LangGraph through LangChain's MCP adapters. The same server can be plugged into a second
  harness (smolagents, or a coding agent) to test cross-harness transfer, as in the Hugging Face
  post.
- **Model**: LangChain's `ChatOpenAI`, pointed at an OpenAI-compatible vLLM server with Qwen's
  tool-call parser. For the frontier evaluation, only the URL and the model name change.
- **Execution**: everything runs in the same process or on the same machine (read-only DuckDB,
  pandas sandbox), without Docker, so it is compatible with HF Jobs. Training and evaluation use
  in-process tools (no subprocess per episode); the MCP server wraps the same implementations for
  cross-harness tests.
- **Local model server**: `varia-harness serve-local` serves a Qwen model with transformers
  behind an OpenAI-compatible API and parses Qwen3.5's XML tool calls, for development on a CPU
  or a small GPU without vLLM.
- **Traces**: every episode is serialised (messages, tool calls, outputs, reward) as JSONL. These
  traces feed SFT, debugging and the articles.

| Tool | Input | Output | Hard mode |
| --- | --- | --- | --- |
| `list_tables` | — | Table names and row counts | Included |
| `describe_table` | Table name | Columns, types, 3 example values, keys | Included |
| `search_schema` | Natural-language query | Relevant sub-graph returned by the schema linker | Included |
| `sql` | DuckDB query | At most 50 rows, 10 s timeout | Included |
| `python` | Pandas code on the last `sql` result | Truncated text output | Included |
| `driver_tree` | DAG node | Children and decomposition formula | Included |
| `lineage` | Table or KPI | Upstream tables and transformations | Included |
| `decompose` | KPI, periods, dimension | Automatic price / volume / mix split | **Removed** (too easy) |
| `submit` | JSON answer | End of the episode | Included |

**Budget per episode**: at most 30 tool calls and about 16,000 tokens of context. The context
stays short thanks to truncated outputs.

**Answer format (`submit`)**

```json
{
  "verdict": "business",
  "cause": {"node": "price", "segment": {"region": "South", "product_line": "B"}},
  "impact_eur": -1240000,
  "evidence": ["fct_sales.net_amount", "dim_region.region_name", "dag:price/South"],
  "explanation": "Average price of line B fell 9% in the South, volumes stable."
}
```

`verdict` is `business`, `data` or `none`. The explanation is free but short (under 300
characters) and does not enter the reward.

**Token proxy**: an OpenAI-compatible proxy between `ChatOpenAI` and vLLM records the token ids
and logprobs of every call. LangGraph does not need to know: it talks to a normal OpenAI API. The
trainer learns on these exact tokens, as in the Hugging Face post, which avoids tokenisation
drift between replayed text and what the model actually generated. Python version first, an
optional Rust version later.

**Watch point**: phase 0 must check that Qwen's tool-call format survives the LangGraph → proxy →
vLLM chain, and measure LangGraph's overhead per episode. If it is too heavy for thousands of
rollouts, keep LangGraph but run episodes asynchronously in parallel.

## Graph-aware schema linker (varia-linker)

A small encoder receives the question and the schema graph and returns the useful sub-graph
(tables, columns, joins) in a few tens of milliseconds on CPU. This is the representation-learning
side of the project.

**Architecture**

1. **Text encoding**: each schema node is serialised (`table.column : type, example values,
   description`) and encoded together with the question by a 30-150M bidirectional encoder
   (ModernBERT, Ettin or similar).
2. **Graph propagation**: 2 or 3 message-passing layers (GAT or GraphSAGE) along table-column,
   foreign-key and lineage edges. A useful column makes its table and joins more likely.
3. **Scoring head**: a relevance probability per node, then extraction of a connected sub-graph
   (minimum spanning tree over the selected nodes, so that the joins exist).

**Free labels**

- From varia-env: the columns of each task's oracle query and evidence path.
- From Spider and BIRD: the columns of the reference SQL queries, for pre-training on real
  schemas.

**Loss**: binary cross-entropy per node, plus a contrastive term (useful nodes against decoys
drawn from the same table).

**Baselines**

| Baseline | Principle |
| --- | --- |
| BM25 | Lexical search over names and descriptions |
| Generic embeddings | Question ↔ node cosine similarity with an open embedding model |
| Text-only encoder | Same model as varia-linker, without graph layers |
| LLM with the full schema | The model gets the whole schema in its prompt (impossible beyond a certain size) |

**Metrics**: recall@k of useful columns, size of the returned sub-graph, share of joinable
sub-graphs, 95th-percentile CPU latency. The key curve: recall as a function of schema size
(10 → 500 tables), for each method.

## RL training (varia-agent)

A LoRA is trained with GRPO inside the harness, on tasks filtered so that the base model solves
them sometimes. Two sizes: 2B to iterate fast, 4B for the final results.

**Models**: Qwen3.5-2B then Qwen3.5-4B (the latest small Qwen generation; revisit if a newer one ships),
checking tool-calling support in vLLM and TRL. Thinking mode off during rollouts, as in the post.

**Reward**

```latex
R = 0.5\,C + 0.2\,I + C\,(0.2\,E + 0.1\,T) - 0.2\,F
```

| Term | Definition | Value |
| --- | --- | --- |
| C | Correct verdict, node and segment | 0 or 1 |
| I | Impact: 1 if the relative error is ≤ 5%, linear decay to 0 at 20% | 0 to 1 |
| E | Coverage of the reference evidence path by the objects actually inspected | 0 to 1 |
| T | Efficiency: 1 − tool calls / budget | 0 to 1 |
| F | Invalid format, invented column or blown budget | 0 or 1 |

E and T only count when the cause is right (factor C): a clean investigation that concludes
wrong, or a fast wrong answer, earns nothing extra. On control tasks, C is 1 when the verdict is
`none`.

**Curriculum and filtering**

1. Qualification: the base model attempts each task 4 times; tasks solved 1 to 3 times are kept.
2. Staged curriculum: on schema size (10 → 50 → 200 tables) and number of causes, moving to the
   next stage when the success rate exceeds 60%.
3. Continuous regeneration: the generator is infinite, so tasks that became too easy are retired
   and new ones drawn. No overfitting to a fixed set.

### SFT: does it help?

This is a research question in its own right, and a good article. SFT is kept simple: TRL's
`SFTTrainer`, LoRA, loss on assistant turns only (tool calls and final answer), 1 to 2 epochs on
1,000 to 5,000 trajectories, 1 to 3 hours on an L4 or L40S GPU.

**Three trajectory sources, compared**

| Source | Principle | Cost | Risk |
| --- | --- | --- | --- |
| Scripted expert | The generator knows the evidence path: a script plays the right tool calls in a plausible order and writes the answer | Free and unlimited | Stereotyped trajectories, no exploration and no recovered mistakes |
| Frontier distillation | A frontier model plays in the same LangGraph harness; high-reward trajectories are kept (rejection sampling) | API budget | A style that is hard for a small model to imitate |
| Self-distillation (RFT) | Base Qwen attempts each task 8 times; its own successes are kept | A little GPU | Little data if the base model is weak |

**Experimental design** (at comparable compute)

| Arm | Description |
| --- | --- |
| Base | Untrained Qwen, in the harness |
| SFT only | One variant per trajectory source |
| RL only | GRPO straight from the base model |
| SFT then RL | GRPO from the best SFT |

**Hypotheses**

1. SFT speeds up the start of RL (more qualified tasks at the first stage), especially at 2B.
2. SFT alone improves format and tool use but generalises worse than RL to unseen causes and to
   varia-real.
3. SFT on the scripted expert reduces trajectory diversity and can slow RL down afterwards. This is
   measured with pass@8 and policy entropy, not only pass@1.

Expected result: a quantified answer to "should a small agent get SFT before RL?", by model size
and trajectory source.

**Starting configuration**

| Parameter | 2B | 4B |
| --- | --- | --- |
| Trainer | `GRPOTrainer` or `AsyncGRPOTrainer` (TRL) | Same |
| LoRA | rank 32, `all-linear` targets | Same |
| Learning rate | 2e-5, sweep 1e-5 / 5e-5 | Same |
| Rollouts per task (group size) | 8 | 8 |
| Generation | vLLM colocated on the same GPU | Same |
| HF Jobs GPU | L40S (48 GB) | A100 (80 GB) or RTX PRO 6000 (96 GB) |
| Checkpoints | Pushed to the Hub every 25 steps | Same |

**Safety**: read-only DuckDB connection, per-query timeout, Python sandbox without network or
file system access, logging of blocked calls.

## Evaluation, baselines and ablations

varia-bench is frozen once and for all (published seeds) and kept apart from training tasks. Each
model gets one attempt per task, at a fixed temperature, with the same tool budget.

**Test splits**

| Split | What it tests | Indicative size |
| --- | --- | --- |
| In-distribution | Same cause families and schemas as in training | 300 tasks |
| Unseen causes | 2 cause types never seen (for instance cannibalisation, unit change) | 100 |
| Real schemas | BIRD and Spider 2.0 skeletons | 100 |
| Large schemas | 300 to 500 tables, larger than in training | 100 |
| Controls | No anomaly | 60 |

On top of these comes **varia-real** (100 to 150 tasks with real causes, see the Public data
section): the most important test for the project's credibility, since it checks that learning on
planted causes transfers to the real world. Splits in "real + perturbation" and "calibrated
synthetic" modes are reported separately.

**Agent metrics**: cause accuracy, impact error, grounded-investigation rate (right cause *and*
path covered), lucky-guess rate (right cause, path not covered), false-alarm rate on controls,
tool calls, tokens and cost per task.

**Agent baselines**

| Baseline | Role |
| --- | --- |
| Deterministic heuristic | Automatic price / volume / mix decomposition, then the largest contributing segment. A strong baseline that is often forgotten. |
| Base model, same harness | Measures the gain from RL |
| Frontier model via API, same harness | Reference ceiling and cost per task |
| DataTrace agent, if its code is available | Comparison with the literature on data causes |

**Ablations (the heart of the paper)**

| Ablation | Question |
| --- | --- |
| No linker / text-only linker / graph-aware linker | What does the schema structure bring? |
| Schema size from 10 to 500 tables | When does the small model without a linker collapse? |
| Reward C only / C + I / full | Does the evidence-path term reduce lucky guesses? |
| Business causes only / data only / mixed | Does the model learn to tell a real variance from a bug? |
| 2B vs 4B, with and without RL | RL gain by model size |
| `decompose` tool available or not | Does the agent reason, or lean on the tool? |

The **SFT arms** described in the training section (base, SFT only by source, RL only, SFT then
RL) are added, evaluated on every split with pass@1, pass@8 and trajectory diversity.

**Human check**: 50 randomly drawn tasks are reviewed for realism and lack of ambiguity. Ideally,
a practising FP&A controller reviews 20 of them.

## Compute and HF Jobs budget

The budget is about €50 ($55) per month on Hugging Face Jobs, billed per minute with no
subscription required. A small local GPU (GTX 1650 Ti, 4 GB) is only used for debugging: the full
loop runs on a tiny model and 5 tasks before any paid job.

| Item | GPU | Hourly price | Estimated duration | Estimated cost |
| --- | --- | --- | --- | --- |
| Task qualification (2B, 4 attempts) | L4, 24 GB | $0.80 | 4 to 6 h | $3 to $5 |
| Linker training | L4, 24 GB | $0.80 | 3 to 5 h per run | $3 to $4 |
| GRPO run, 2B | L40S, 48 GB | $1.80 | 8 to 12 h | $15 to $22 |
| GRPO run, 4B | A100, 80 GB | $2.50 | 10 to 15 h | $25 to $38 |
| Full varia-bench evaluation (one model) | L4 or L40S | $0.80 to $1.80 | 2 to 4 h | $2 to $7 |
| Frontier baseline via API (660 tasks) | — | — | — | To measure on 20 tasks before launching everything |

Each SFT run costs about 1 to 3 hours of L4 or L40S ($1 to $6), around fifteen dollars for all SFT
arms. Public-data ingestion runs locally or on a CPU job (a few cents per hour). Frontier
distillation is the item to watch: to be priced after measuring 20 tasks.

Durations are estimates to confirm with the first run. Prices come from the HF Jobs price list as
of December 2026.

**Rules**

- Always an explicit `--timeout` (30 minutes by default), with checkpoints pushed to the Hub so
  that runs can resume.
- A per-run spending log in the repo: the total cost will be a headline number of the articles.
- Light months (generator, linker) save budget for the 4B RL months.

**Estimated total**: €300 to €450, of which less than €200 for training the final 4B agent.

## Timeline and milestones

The timeline assumes about 20 hours per week, roughly 9 of them spent building at weekends.

| Phase | Period | Content | Exit criterion |
| --- | --- | --- | --- |
| 0. Foundations | Dec 14 → Jan 10 | Repos, LangGraph harness + MCP server (3 tools), Olist and Online Retail II ingested into DuckDB, generator v0 in "real + perturbation" mode (5 business causes, controls), base Qwen and a frontier model measured on 50 tasks | The frontier model solves 40 to 80%; the LangGraph → vLLM chain handles Qwen's tool calls |
| 1. Data and generator v1 | Jan 11 → Feb 14 | SEC XBRL, OFGL, ECB and BIRD / Spider 2.0 skeletons ingested; calibrated distributions; 3 complete graphs, data causes, validation; varia-bench v0.1; varia-real labelling starts | Benchmark published, article 1 |
| 2. SFT | Feb 15 → Mar 7 | Scripted-expert, RFT and frontier trajectories; 2B SFT runs; first "SFT only" results | First adapter published, article 2 (SFT: what works and what does not) |
| 3. RL | Mar 8 → Apr 11 | Token proxy, qualification, 2B GRPO from the base model and from the best SFT | Answer to "does SFT help?" at 2B, article 3 |
| 4. Schema linker | Apr 12 → May 23 | Spider and BIRD pre-training, training on varia-env, graph layers, curves by schema size | The graph-aware linker beats the text-only encoder on large schemas, article 4 |
| 5. Final agent and ablations | May 24 → Jul 4 | 4B agent with the linker, every ablation (including SFT at 4B), full varia-real, linker served in Rust | Complete ablation table |
| 6. Paper | Jul 5 → Aug 15 | Writing, arXiv, workshop submission (deadlines to check from May) | Paper on arXiv |
| 7. Product | Sep → Oct | Public demo (Space) on open data, PyPI packages, 10 external users | Article 5 |

**Phase 0 checklist** (results in
[varia-eval/docs/phase0.md](https://github.com/aurelSteve77/varia-eval/blob/main/docs/phase0.md))

- [x] Create the repos (uv, ruff, mypy, pytest, CI) and the shared models.
- [x] Download Olist and Online Retail II (plus ECB rates and calendars), load them into DuckDB.
- [x] Build the LangGraph agent with 6 tools, in-process and through an MCP server.
- [x] Budget, planted causes (price, volume, duplicating join, unit change, controls), oracle
      queries and identifiability check on real data; 100 validated tasks.
- [x] Heuristic baseline on the 100 tasks; Qwen3.5-2B smoke test through the harness on CPU.
- [ ] Create the empty varia-bench dataset on the Hub (needs a Hugging Face token).
- [ ] Have a frontier model solve 5 tasks through the harness (needs an API key).
- [ ] Run a 5-minute HF test job with vLLM and Qwen3.5-2B (needs a token and credits).

## Deliverables and communication

Every phase publishes something usable on its own: even if the project stops halfway, the
portfolio stays solid.

| Deliverable | Type | Phase |
| --- | --- | --- |
| `varia-ingest` | Ingestion and scraping pipelines for the public data | 1 |
| `varia-env` | Python package (generator, verifiers) on PyPI and GitHub | 1 |
| `varia-bench` | Hugging Face dataset with seeds, splits and a datasheet | 1 |
| SFT trajectories | LangGraph trajectory dataset (scripted expert, RFT, frontier), reusable for SFT | 2 |
| `varia-agent-1.7b` | LoRA adapter and model card with training cost | 2 |
| `varia-linker` (2 sizes) | Graph-aware encoder on the Hub, ONNX export | 4 |
| `varia-linker-rs` | Rust crate serving the linker | 5 |
| `varia-agent-4b` | Final adapter, GGUF version for local use | 5 |
| `varia-real` | Evaluation split with real causes | 5 |
| Paper | arXiv, then a workshop | 6 |
| Demo | Hugging Face Space and `varia-front`: pick a scenario, watch the agent investigate and show its path in the graph | 7 |

**Articles**

1. Building a verifiable RL environment for financial variance analysis, grounded in real public
   data.
2. SFT for small agents: scripted experts, self-distillation or frontier traces?
3. Does SFT help before RL? GRPO on a 2B variance-analysis agent, for under X €.
4. Schema linking on graphs: when does structure beat text?
5. From planted causes to real ones: what transfers, and a local FP&A analyst agent.

**Short posts**: one per week, taken from the project log (a chart, a failure, a number). The
headline visual: the demo where the agent walks up the causal graph to the cause.

## Risks and mitigations

| Risk | Warning sign | Mitigation |
| --- | --- | --- |
| Synthetic tasks too easy or unrealistic | The frontier model exceeds 90%, or the heuristic beats every model | Real schema skeletons, distractors, multiple causes, human review |
| Reward hacking (guessing the most frequent cause) | Good accuracy but low evidence-path coverage | Balanced taxonomy, E term, control tasks |
| Base model too weak at the start | Fewer than 10% of tasks qualify | SFT warm start, curriculum starting at 10 tables |
| GRPO instability | Rollout collapse, falling reward | Lower learning rate, frequent checkpoints, small tuning runs first |
| Compute budget overrun | More than $55 spent before the end of the month | Systematic local debugging, stay at 2B until phase 4 |
| Overlap with DataTrace or upcoming work | A new paper on the same topic | Stress business causes, RL training and the graph; cite and compare |
| Lack of time | Two missed exit criteria in a row | Drop the graph-aware linker (keep the text version) before dropping RL |
| Olist's non-commercial license vs a paid product | — | Olist is used for research and the benchmark; the product demo uses openly licensed sources (Online Retail II, SEC, OFGL) |
| Scraping blocked (SEC, public portals) | 403 or 429 responses | User-Agent with a contact, under 10 requests per second, local cache, bulk archives rather than request by request |
| Vague or multiple MD&A explanations | Labellers disagree | Keep only cases where management quantifies the main cause, double-label a sample |
| Natural noise in real data hides the planted cause | Identifiability check fails often | Identifiability computed on the real residual, ambiguous tasks rejected |

**Open questions**

- Are the voted budgets of local authorities published next to the realised accounts (OFGL,
  data.gouv.fr)? If so, they give a real public budget-versus-actual pair.
- How many varia-real tasks can be hand-labelled reliably? Aim for 100, accept 60 if quality
  requires it.
- Is LangGraph's overhead per rollout acceptable at RL scale? To measure in phase 0.
- What API budget for frontier distillation? To set after measuring 20 tasks.

## Sources

- [Introducing harness adapters](https://huggingface.co/blog/harness-adapters-at-scale):
  Hugging Face, November 20, 2026, the recipe Varia follows.
- [DataTrace: Benchmarking Data Agents for Evidence-Grounded Root-Cause Localization](https://arxiv.org/pdf/2611.18926):
  the closest work, to cite.
- [HF Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing): price list as of December 2026.
- [EDGAR Application Programming Interfaces](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
  and [Accessing EDGAR Data](https://www.sec.gov/os/accessing-edgar-data): XBRL API without a key,
  mandatory User-Agent, 10 requests per second.
- [Comptes consolidés des communes 2018-2025 (OFGL)](https://www.data.gouv.fr/datasets/comptes-consolides-des-communes-2018-2025)
  and [financial data on data.ofgl.fr](https://www.collectivites-locales.gouv.fr/node/2451): real
  accounts of French local authorities.
- [Olist, Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce):
  about 100,000 orders from 2016 to 2018, CC BY-NC-SA 4.0 license
  ([description](https://scripts-and-tables.github.io/daa/data/)).
- [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
  [BIRD](https://bird-bench.github.io), [Spider 2.0](https://spider2-sql.github.io): public
  databases and schemas (licenses to check before use).
- [Repo2RLEnv](https://github.com/huggingface/Repo2RLEnv) and
  [safeagents](https://github.com/huggingface/safeagents): tools cited in the Hugging Face post.
