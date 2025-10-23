.PHONY: test run

test:
	python -m pytest -q

run:
	python - <<'PY'
import asyncio, sys
sys.path.insert(0, '')
from benches.harness import run_bench
asyncio.run(run_bench('bench_config.yaml'))
PY
