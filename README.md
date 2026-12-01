# Agent Evaluation Harness and Router

## What this is

An AI **agent** is a model that can use tools to get a task done: search a document, query a database, do a calculation, and try again when something goes wrong.

Models are good at different things, so some systems add a **router**, which picks a model for each task. That adds complexity. This project gives every model the same tasks, lets the router learn from the results, then tests it on new tasks against just using one model for everything.

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/router-explainer-phone.svg">
  <img alt="Every model does the same practice tasks, the results are recorded, and a router is compared with using one model" src="docs/assets/router-explainer.svg">
</picture>

## Is a router worth it?

From [`results/main.sqlite`](results/main.sqlite): 360 attempts on one RTX 5090. Every figure
here is recalculated from it by [`tests/test_findings.py`](tests/test_findings.py).

- **The router didn't improve accuracy.** On the test tasks the learned router answered 45 of
  45, as did either Qwen model used alone.
- **Whether it saved time depends on the comparison.** Choosing one model from the training
  tasks, as you would in practice, picks Qwen Q6_K, the only one with no training failures.
  The router beat that: 1.9 s against 2.2 s on average, and 0.274 Wh of GPU energy against
  0.327 Wh per task. But always using Qwen Q4_K_M, which looks best only with hindsight,
  was quicker still at 1.8 s and 0.252 Wh.
- **The smaller Qwen file did almost as well.** Over all tasks Qwen Q4_K_M answered 89 of 90 correctly
  against 90 of 90 for Q6_K, using 0.255 Wh per task against 0.314 Wh. Its one miss gave the
  right words but left out the required `ANSWER:` line.
- **Most failures were a model repeating itself.** No attempt by any model made an invalid
  tool call. 13 of the 14 failures ran into the eight-step limit: nine by Muse Glimmer
  and four by Inkling, which kept trying new calls instead of answering.
- **The biggest differences were on tasks where something goes wrong.** Muse Glimmer answered 23 of 30 error-recovery
  tasks; the others 28 to 30.
- **A second run gave the same results.** An earlier complete run of the same tasks and settings
  ([outcomes](results/earlier-run-outcomes.csv)) gave the same outcome, answer and number of
  calls on all 360 attempts. Timings were not compared.

The task set is too easy for the strongest models: it can show that a model struggles, but
not which of two good ones is better.

## Full results

<!-- results:start -->
Run `main`: 30 tasks × 3 repeats × 4 models on NVIDIA GeForce RTX 5090, temperature 0.6. Raw attempts with full traces: `results/main.sqlite`.

### Models

| Model | Correct | 95% interval | Correct using the required tools | Valid tool calls | No usable answer | Seconds p50 / p95 | Output tokens/s | Wh per task | Load s |
|---|---|---|---|---|---|---|---|---|---|
| Muse Glimmer 30B | 90% | 82%–97% | 90% | 100.0% | 9/90 | 3.8 / 10.9 | 148 | 0.696 | 6.4 |
| Qwen 3.8 27B Q6_K | 100% | 100%–100% | 100% | 100.0% | 0/90 | 1.7 / 5.0 | 99 | 0.314 | 8.5 |
| Qwen 3.8 27B Q4_K_M | 99% | 97%–100% | 99% | 100.0% | 1/90 | 1.5 / 4.3 | 120 | 0.255 | 6.5 |
| Inkling 2 Mini | 96% | 89%–100% | 96% | 100.0% | 4/90 | 3.5 / 11.5 | 89 | 0.390 | 8.7 |

![Success and latency by model](results/plots/models.png)

### Success by category

| Model | data_lookup | multi_step | error_recovery |
|---|---|---|---|
| Muse Glimmer 30B | 29/30 | 29/30 | 23/30 |
| Qwen 3.8 27B Q6_K | 30/30 | 30/30 | 30/30 |
| Qwen 3.8 27B Q4_K_M | 30/30 | 30/30 | 29/30 |
| Inkling 2 Mini | 30/30 | 28/30 | 28/30 |

### Router, scored on the test tasks only

| Policy | Correct | Success | Mean seconds | Mean Wh | Fallbacks |
|---|---|---|---|---|---|
| Always Muse Glimmer 30B | 42/45 | 93% | 4.7 | 0.656 | 0 |
| Always Qwen 3.8 27B Q6_K | 45/45 | 100% | 2.2 | 0.327 | 0 |
| Always Qwen 3.8 27B Q4_K_M | 45/45 | 100% | 1.8 | 0.252 | 0 |
| Always Inkling 2 Mini | 43/45 | 96% | 4.9 | 0.430 | 0 |
| Rules router | 45/45 | 100% | 2.1 | 0.311 | 0 |
| Learned router | 45/45 | 100% | 1.9 | 0.274 | 0 |
| Learned router, 2.5s budget | 45/45 | 100% | 1.9 | 0.274 | 0 |
| Best possible (hindsight) | 45/45 | 100% | 1.7 | 0.245 | 0 |

First choice per category:

| Category | Learned choice | Rules choice |
|---|---|---|
| data_lookup | Qwen 3.8 27B Q4_K_M | Qwen 3.8 27B Q4_K_M |
| multi_step | Qwen 3.8 27B Q4_K_M | Qwen 3.8 27B Q6_K |
| error_recovery | Qwen 3.8 27B Q6_K | Qwen 3.8 27B Q6_K |

### Tasks that failed most

| Task | Failed attempts |
|---|---|
| er07 | 4/12 |
| er05 | 2/12 |
| er09 | 2/12 |
| ms06 | 2/12 |
| dl04 | 1/12 |
| er06 | 1/12 |
<!-- results:end -->

## The tasks

| Category | What it tests | Count |
|---|---|---|
| `data_lookup` | Find one fact with one tool | 10 |
| `multi_step` | Combine several lookups and arithmetic | 10 |
| `error_recovery` | Injected faults, wrong names, missing data, impossible sums | 10 |

Each category has five training and five test tasks. The tools are a calculator, keyword
search and reading over ten invented documents, and read-only SQL over a small invented
database. Every task carries a reference solution, which the tests execute through the real
tools to show that the task is solvable and its expected answer follows.

## How it works

How well do local models handle tool-using tasks, and does routing each task to a model
chosen from past measurements beat always using one model?

The harness runs 30 tasks against each model through a real tool-calling loop, records
every message and tool call, scores the answers, and compares routing policies on tasks the
router did not learn from.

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

## Running it

![The demo: task checks, results for four models, and the router compared with using one model](docs/assets/agent-eval-demo.gif)

*Made from the commands' real output. It doesn't run a model.*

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

---

[Write-up](https://harrychipman.com/posts/AgentEvaluation-Post.html) · [Results](docs/results.md) ·
[Architecture](docs/architecture.md) · [Threat model](docs/threat-model.md) · MIT licence
