import asyncio
from benches.util import stopwatch, write_jsonl
from benches.providers import MockProvider
import os, json


def test_stopwatch():
    with stopwatch() as sw:
        pass
    assert callable(sw)


def test_write_jsonl():
    import tempfile, pathlib
    data = [{"a": 1}, {"b": 2}]
    td = tempfile.TemporaryDirectory()
    p = pathlib.Path(td.name) / "out.jsonl"
    write_jsonl(str(p), data)
    text = p.read_text(encoding='utf8')
    lines = [l for l in text.splitlines() if l.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["a"] == 1


def test_mock_provider_event_loop():
    mp = MockProvider(delay=0)
    async def _run():
        out = await mp.generate('Q: Capital of France? A:', system=None)
        assert 'Paris' in out['output'] or out['output'] == 'unknown'
    asyncio.run(_run())
