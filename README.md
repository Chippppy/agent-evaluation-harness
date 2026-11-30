# Agent Evaluation Harness and Router

**Status:** In progress. The measurement run is pending.

How well do local models handle tool-using tasks, and does routing each task to a model
chosen from past measurements beat always using one model?

The harness runs 30 tasks against each model through a real tool-calling loop, records
every message and tool call, scores the answers, and compares routing policies on tasks the
router did not learn from.

## Results

<!-- results:start -->
No results yet.
<!-- results:end -->

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
make reproduce      # rebuild every table and the router comparison from results/main.sqlite
make test           # lint and tests, no GPU needed
```

To measure again you need an NVIDIA GPU, [llama.cpp](https://github.com/ggml-org/llama.cpp)
and the model files named in [`config/matrix.toml`](config/matrix.toml):

```bash
cp config/paths.example.toml config/paths.local.toml    # point at your files
uv run agent-eval run --run-id try --pilot --limit 3    # short check
make measure RUN=mine                                   # full run; repeat to resume
```

The runner starts one `llama-server` at a time. It refuses to start if the GPU is in use or
its port is taken, and never stops other processes.

## Tasks

| Category | What it tests | Count |
|---|---|---|
| `data_lookup` | Find one fact with one tool | 10 |
| `multi_step` | Combine several lookups and arithmetic | 10 |
| `error_recovery` | Injected faults, wrong names, missing data, impossible sums | 10 |

Each category has five training and five test tasks. The tools are a calculator, keyword
search and reading over ten invented documents, and read-only SQL over a small invented
database. Every task carries a reference solution, which the tests execute through the real
tools to show that the task is solvable and its expected answer follows.

## Method

- **Scoring.** A task succeeds if the final `ANSWER:` line matches the expected number, text
  or list. "Correct using the required tools" additionally requires a valid call to the
  tools a grounded answer needs, which separates looking something up from guessing it.
- **Tool-call validity.** The share of calls naming an offered tool with arguments that
  match its JSON Schema.
- **Repeats.** Three per task, with different seeds at temperature 0.6.
- **Uncertainty.** 95% bootstrap intervals that resample whole tasks.
- **Cost.** Local inference has no per-call fee, so the report gives GPU energy per task,
  integrated from `nvidia-smi` power readings.
- **Router.** Policies see only a task's category. The learned policy picks, per category,
  the model with the best training success, then the lowest latency. Every policy falls
  back to another model if one gives no usable answer.

## Limitations

- **No hosted model has been measured.** The client works with any OpenAI-compatible
  endpoint, but the local-versus-hosted comparison is not done.
- Thirty tasks, fifteen of them for testing, are enough to separate large differences only.
- The router is evaluated by replaying recorded results. It ignores the time needed to swap
  models on a single GPU, which is reported separately as load time.
- The router is given the task category; it does not classify prompts.
- No LLM judge: all scoring is exact or numeric matching, so tasks are written to have
  checkable answers.
- Server launch flags come from the author's own setups and differ between models.
- All four models are 26B to 30B. There is no small general-purpose model: the one available,
  a 4B fine-tune for 3D code, made no tool calls in the pilot and was excluded.

[Architecture](docs/architecture.md) · [Threat model](docs/threat-model.md) · MIT licence
