from __future__ import annotations
import time, json, pathlib
try:
    import orjson
except Exception:
    orjson = None
from contextlib import contextmanager

@contextmanager
def stopwatch():
    t0 = time.perf_counter()
    yield lambda: time.perf_counter() - t0

def write_jsonl(path: str, rows):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # prefer orjson for speed, fall back to stdlib json
    if orjson:
        with p.open('wb') as f:
            for r in rows:
                f.write(orjson.dumps(r) + b"\n")
    else:
        with p.open('w', encoding='utf8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
