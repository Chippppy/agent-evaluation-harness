# Threat model

The harness runs untrusted model output as tool calls on the developer's machine.

| Threat | Mitigation | What remains |
|---|---|---|
| Arbitrary code through the calculator | Parses to a syntax tree and evaluates only numbers and arithmetic; bounded exponents and results | Python's parser itself is trusted |
| Changing data or reading files through SQL | In-memory database; SQLite's authorizer permits reads only; instruction budget stops runaway queries | A query within budget can still use some CPU and memory |
| Reading files through the document tool | Names are looked up in the fixed document list; paths are never built from model input | None known |
| Runaway tool loops | Step limit and per-task time limit | A single very long generation is bounded only by the token and time limits |
| Interfering with other GPU work | Refuses to start if the GPU or port is busy; stops only its own server | Another program starting mid-run would distort timings |
| Publishing private data in results | Stored commands keep path placeholders; tool data is invented; server logs are not committed | Error messages from a remote endpoint are stored as received |

All data is invented. No API keys are needed for local models.
