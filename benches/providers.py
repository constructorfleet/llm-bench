from __future__ import annotations
import abc, time
import httpx
from typing import Any, Dict, Iterable, Optional


class Provider(abc.ABC):
    @abc.abstractmethod
    async def generate(self, prompt: str, *, system: Optional[str] = None, options: dict | None = None) -> dict:
        ...

    @abc.abstractmethod
    async def tokenize(self, text: str) -> int:
        ...


class OllamaProvider(Provider):
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120))

    async def generate(self, prompt: str, *, system: Optional[str] = None, options: dict | None = None) -> dict:
        payload = {
            "model": self.model,
            "prompt": prompt if not system else f"<|system|>{system}</s>\n{prompt}",
            "stream": False,
        }
        if options:
            payload.update({"options": options})
        t0 = time.perf_counter()
        r = await self._client.post(f"{self.base_url}/api/generate", json=payload)
        t1 = time.perf_counter()
        r.raise_for_status()
        data = r.json()
        return {
            "output": data.get("response", ""),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "ttft_s": data.get("prompt_eval_duration", 0) / 1e9 if data.get("prompt_eval_duration") else None,
            "latency_s": t1 - t0,
        }

    async def tokenize(self, text: str) -> int:
        r = await self._client.post(f"{self.base_url}/api/tokenize", json={"model": self.model, "input": text})
        r.raise_for_status()
        return len(r.json().get("tokens", []))


class OpenAIStyleProvider(Provider):
    def __init__(self, api_base: str, model: str, api_key: Optional[str] = None):
        self.api_base = api_base.rstrip("/")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=self.api_base, headers=headers, timeout=httpx.Timeout(120))

    async def generate(self, prompt: str, *, system: Optional[str] = None, options: dict | None = None) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages, "stream": False}
        if options:
            payload.update(options)
        t0 = time.perf_counter()
        r = await self._client.post("/v1/chat/completions", json=payload)
        t1 = time.perf_counter()
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return {
            "output": choice,
            "prompt_eval_count": usage.get("prompt_tokens"),
            "eval_count": usage.get("completion_tokens"),
            "ttft_s": None,
            "latency_s": t1 - t0,
        }

    async def tokenize(self, text: str) -> int:
        # Generic fallback: hit /v1/tokenize if your gateway supports it, else naive split
        try:
            r = await self._client.post("/v1/tokenize", json={"model": self.model, "input": text})
            r.raise_for_status()
            return len(r.json().get("tokens", []))
        except Exception:
            return len(text.split())


class MockProvider(Provider):
    """A tiny in-repo mock provider for local testing. It uses simple heuristics to answer tiny QA items."""
    def __init__(self, delay: float = 0.01):
        self.delay = delay

    async def generate(self, prompt: str, *, system: Optional[str] = None, options: dict | None = None) -> dict:
        import asyncio, time
        t0 = time.perf_counter()
        await asyncio.sleep(self.delay)
        lower = prompt.lower()
        out = "unknown"
        if 'capital of france' in lower or 'capital of france?' in lower:
            out = 'Paris'
        else:
            # simple addition like '2+2' or '2 + 2'
            import re
            m = re.search(r"(\d+)\s*\+\s*(\d+)", prompt)
            if m:
                try:
                    out = str(int(m.group(1)) + int(m.group(2)))
                except Exception:
                    out = 'unknown'
        t1 = time.perf_counter()
        return {"output": out, "latency_s": t1 - t0, "prompt_eval_count": None, "eval_count": len(out.split())}

    async def tokenize(self, text: str) -> int:
        return len(text.split())
