from __future__ import annotations
import asyncio, json, os, signal
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from .providers import OllamaProvider, OpenAIStyleProvider
from .metrics import exact_match, token_f1, bleu, rouge_l, mc_accuracy
from .monitor import ResourceMonitor
from .util import stopwatch, write_jsonl

# optional heavy deps are imported lazily inside run_bench


@dataclass
class BenchConfig:
    run_name: str
    provider: Dict[str, Any]
    io: Dict[str, Any]
    prompt: Dict[str, Any]
    limits: Dict[str, Any]
    load: Dict[str, Any]
    metrics: Dict[str, Any]


async def _load_provider(cfg: Dict[str, Any]):
    kind = cfg.get('kind')
    if kind == 'ollama':
        return OllamaProvider(cfg['base_url'], cfg['model'])
    if kind == 'openai':
        return OpenAIStyleProvider(cfg['api_base'], cfg['model'], cfg.get('api_key'))
    if kind == 'mock':
        from .providers import MockProvider
        return MockProvider()
    raise ValueError(f"Unknown provider kind: {kind}")


async def _worker(name: str, queue: asyncio.Queue, provider, sysmsg, tmpl, options, results, norm):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done(); break
        rec = item
        prompt = tmpl.format(**rec)
        with stopwatch() as sw:
            out = await provider.generate(prompt, system=sysmsg, options=options)
        latency_s = out.get('latency_s') or sw()
        text = out['output'].strip()
        row = {
            'id': rec.get('id'),
            'latency_s': latency_s,
            'output': text,
            'target': rec.get('target'),
            'prompt_eval_count': out.get('prompt_eval_count'),
            'eval_count': out.get('eval_count'),
        }
        # accuracy
        if 'choices' in rec and rec.get('answer') is not None:
            row['acc'] = mc_accuracy(text, rec['answer'], rec['choices'], norm)
        if rec.get('target') is not None:
            row['em'] = exact_match(text, rec['target'], norm)
            row['f1'] = token_f1(text, rec['target'], norm)
            b = bleu(text, rec['target'])
            if b is not None: row['bleu'] = b
            r = rouge_l(text, rec['target'])
            if r is not None: row['rougeL'] = r
        results.append(row)
        queue.task_done()


async def run_bench(config_path: str):
    import yaml
    cfg = BenchConfig(**yaml.safe_load(open(config_path)))
    provider = await _load_provider(cfg.provider)

    try:
        import orjson
    except Exception:
        orjson = None

    # load jsonl as text, skip empty lines
    rows = []
    if orjson:
        with open(cfg.io['dataset_path'], 'r', encoding='utf8') as _f:
            for line in _f:
                line = line.strip()
                if not line:
                    continue
                rows.append(orjson.loads(line))
    else:
        import json as _json
        with open(cfg.io['dataset_path'], 'r', encoding='utf8') as _f:
            for line in _f:
                line = line.strip()
                if not line:
                    continue
                rows.append(_json.loads(line))
    if cfg.limits.get('max_samples'):
        rows = rows[: int(cfg.limits['max_samples'])]

    q = asyncio.Queue()
    for r in rows:
        await q.put(r)
    for _ in range(cfg.load.get('concurrency', 1)):
        await q.put(None)

    results: List[Dict[str, Any]] = []

    mon = ResourceMonitor(os.getpid(), interval_s=0.2)
    mon.start()

    workers = [
        asyncio.create_task(
            _worker(f"w{i}", q, provider, cfg.prompt.get('system'), cfg.prompt.get('template', '{input}'), cfg.provider.get('options'), results, cfg.metrics.get('normalization'))
        )
        for i in range(cfg.load.get('concurrency', 1))
    ]
    try:
        await asyncio.gather(*workers)
    except KeyboardInterrupt:
        # ensure monitor and workers are stopped on Ctrl-C
        for w in workers:
            w.cancel()
        raise
    finally:
        try:
            mon.stop()
        except Exception:
            pass

    # write per-sample
    out_prefix = cfg.io['output_prefix']
    write_jsonl(f"{out_prefix}.jsonl", results)

    try:
        import pandas as pd
        df = pd.DataFrame(results)
    except Exception:
        pd = None
        df = None
    agg = {
        'latency_s': ['mean', 'p50', 'p95', 'min', 'max'],
        'em': 'mean',
        'f1': 'mean',
        'acc': 'mean',
        'bleu': 'mean',
        'rougeL': 'mean',
        'eval_count': 'mean',
    }
    # Custom percentiles
    # safe summary computation if pandas isn't available
    if df is not None and len(df) > 0:
        qtiles = df['latency_s'].quantile([0.5, 0.95]).to_dict() if 'latency_s' in df else {}
        n_samples = int(len(df))
        latency_mean = float(df['latency_s'].mean()) if 'latency_s' in df else None
        latency_p50 = float(qtiles.get(0.5)) if qtiles and qtiles.get(0.5) is not None else None
        latency_p95 = float(qtiles.get(0.95)) if qtiles and qtiles.get(0.95) is not None else None
        try:
            throughput = len(df) / float(df['latency_s'].sum()) if 'latency_s' in df and df['latency_s'].sum() else None
        except Exception:
            throughput = None
        em_mean = float(df['em'].mean()) if 'em' in df and df['em'].count() > 0 else None
        f1_mean = float(df['f1'].mean()) if 'f1' in df and df['f1'].count() > 0 else None
        acc_mean = float(df['acc'].mean()) if 'acc' in df and df['acc'].count() > 0 else None
        bleu_mean = float(df['bleu'].mean()) if 'bleu' in df and df['bleu'].count() > 0 else None
        rouge_mean = float(df['rougeL'].mean()) if 'rougeL' in df and df['rougeL'].count() > 0 else None
        tokens_mean = float(df['eval_count'].mean()) if 'eval_count' in df and df['eval_count'].count() > 0 else None
    else:
        n_samples = len(results)
        latency_mean = latency_p50 = latency_p95 = throughput = None
        em_mean = f1_mean = acc_mean = bleu_mean = rouge_mean = tokens_mean = None

    summ = {
        'n_samples': n_samples,
        'latency_mean_s': latency_mean,
        'latency_p50_s': latency_p50,
        'latency_p95_s': latency_p95,
        'throughput_req_per_s': throughput,
        'em_mean': em_mean,
        'f1_mean': f1_mean,
        'acc_mean': acc_mean,
        'bleu_mean': bleu_mean,
        'rougeL_mean': rouge_mean,
        'tokens_out_mean': tokens_mean,
    }
    try:
        if pd is not None:
            pd.DataFrame([summ]).to_csv(f"{out_prefix}_summary.csv", index=False)
        else:
            # fallback: write minimal csv using stdlib
            import csv
            with open(f"{out_prefix}_summary.csv", 'w', newline='', encoding='utf8') as _f:
                w = csv.DictWriter(_f, fieldnames=list(summ.keys()))
                w.writeheader()
                w.writerow(summ)
    except Exception:
        pass

    # memory timeline: try pandas, else write CSV via stdlib
    try:
        import pandas as pd
        mem_df = pd.DataFrame([s.__dict__ for s in mon.samples])
        mem_df.to_csv(f"{out_prefix}_resources.csv", index=False)
    except Exception:
        import csv
        fields = ['t_s', 'cpu_pct', 'rss_mb', 'gpu_util_pct', 'vram_mb']
        with open(f"{out_prefix}_resources.csv", 'w', newline='', encoding='utf8') as _f:
            w = csv.DictWriter(_f, fieldnames=fields)
            w.writeheader()
            for s in mon.samples:
                w.writerow(s.__dict__)

    # markdown report
    with open(f"{out_prefix}_report.md", 'w') as f:
        f.write("# LLM Bench Report\n\n")
        for k, v in summ.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n## Notes\n- Latency is end‑to‑end per request.\n- Throughput is requests/sec at measured concurrency.\n- See resources.csv for CPU/GPU timeline.\n")
