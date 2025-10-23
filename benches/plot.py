"""Simple plotting helpers for benchmark outputs."""
from __future__ import annotations
import pathlib
from typing import Optional

def plot_resources(csv_path: str, out_png: Optional[str] = None):
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except Exception:
        raise RuntimeError('pandas and matplotlib are required for plotting')

    p = pathlib.Path(csv_path)
    df = pd.read_csv(p)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    if 't_s' in df:
        ax[0].plot(df['t_s'], df['cpu_pct'], label='cpu_pct')
        ax[0].set_ylabel('CPU %')
        ax[1].plot(df['t_s'], df['rss_mb'], label='rss_mb')
        ax[1].set_ylabel('RSS MB')
    else:
        raise RuntimeError('unexpected resources csv format')

    ax[0].legend()
    ax[1].legend()
    if out_png is None:
        out_png = str(p.with_suffix('.png'))
    fig.tight_layout()
    fig.savefig(out_png)
    return out_png
