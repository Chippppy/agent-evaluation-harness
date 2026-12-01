# Architecture

```mermaid
flowchart LR
    T[tasks/*.yaml] --> R[runner]
    C[config/matrix.toml] --> R
    R -->|one at a time| S[llama-server]
    R --> A[agent loop]
    A <-->|chat completions| S
    A <--> X[tools: calculator, documents, SQL]
    A --> Q[scoring]
    Q --> D[(results/ID.sqlite)]
    D --> P[report]
    D --> O[router evaluation]
    O --> P
```

| Module | Responsibility |
|---|---|
| `tasks.py` | Task schema and loading |
| `tools.py` | Tool implementations, argument validation, fault injection |
| `client.py` | OpenAI-compatible chat requests |
| `agent.py` | The tool-calling loop, with step and time limits |
| `scoring.py` | Answer matching and tool-use measures |
| `runner.py` | Server lifecycle, preflight checks, resumable runs, environment record |
| `server.py` | Process control and GPU memory and power sampling |
| `store.py` | SQLite schema: run conditions, models, one row and full trace per attempt |
| `router.py` | Rules and learned policies, fallback, replay evaluation |
| `report.py` | `docs/results.md`, chart and README section |

## One attempt

1. The model receives the system prompt, the task and four tool definitions.
2. Each tool call is validated against the tool's schema, then run or failed according to
   the task's planned faults. The result, or the error, goes back to the model.
3. The loop ends when the model replies without a tool call, or on the step limit, the time
   limit or a transport error.
4. The final answer is scored and the whole trace stored.

A run records a fingerprint of the tasks, system prompt and settings. Resuming with
different ones is refused, so results from different conditions cannot mix.

The commit, driver and hardware of the first session are kept. Each resume adds its own
record beside them, and the report says whether anything changed in between.
