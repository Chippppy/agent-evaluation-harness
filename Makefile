RUN ?= main

# Rebuild the results tables and router comparison from the committed run database.
reproduce:
	uv run agent-eval report --run-id $(RUN)

# Measure again from scratch (needs a GPU and the model files; see the README).
measure:
	uv run agent-eval run --run-id $(RUN)
	uv run agent-eval report --run-id $(RUN)

test:
	uv run --extra dev ruff check .
	uv run --extra dev pytest -q

.PHONY: reproduce measure test
