from __future__ import annotations
import threading, time, os
from dataclasses import dataclass
from typing import List, Optional

# psutil is optional at import time to allow lightweight installs; fall back if missing
try:
    import psutil
    _PS_OK = True
except Exception:
    psutil = None  # type: ignore
    _PS_OK = False

_NV_OK = False
pynvml = None
if not (os.environ.get('LLM_BENCH_SKIP_GPU') == '1'):
    # try to initialize NVML if available; prefer nvidia-ml-py, fall back to pynvml
    try:
        import nvidia_ml_py as nvml_pkg  # preferred package
        try:
            nvml_pkg.nvmlInit()
            pynvml = nvml_pkg
            _NV_OK = True
        except Exception:
            _NV_OK = False
    except Exception:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', FutureWarning)
                import pynvml as nvml_pkg  # type: ignore
            try:
                nvml_pkg.nvmlInit()
                pynvml = nvml_pkg
                _NV_OK = True
            except Exception:
                _NV_OK = False
        except Exception:
            pynvml = None  # type: ignore
            _NV_OK = False


@dataclass
class Sample:
    t_s: float
    cpu_pct: float
    rss_mb: float
    gpu_util_pct: Optional[float]
    vram_mb: Optional[float]


class ResourceMonitor:
    def __init__(self, pid: int, interval_s: float = 0.25, gpu_index: int = 0):
        self.pid = pid
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self._stop = threading.Event()
        self.samples: List[Sample] = []

    def start(self):
        th = threading.Thread(target=self._run, daemon=True)
        th.start()
        self._th = th

    def stop(self):
        self._stop.set()
        self._th.join(timeout=2)

    def _run(self):
        p = None
        if _PS_OK:
            try:
                p = psutil.Process(self.pid)
            except Exception:
                p = None
        nv_dev = None
        if _NV_OK and pynvml:
            try:
                nv_dev = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            except Exception:
                nv_dev = None
        while not self._stop.is_set():
            if p:
                try:
                    cpu = p.cpu_percent(interval=None)
                    mem = p.memory_info().rss / (1024**2)
                except Exception:
                    cpu = 0.0
                    mem = 0.0
            else:
                # fallback values when psutil is not available
                cpu = 0.0
                try:
                    # best-effort: use os.getloadavg when available for a rough CPU indicator
                    load = os.getloadavg()[0]
                    cpu = float(load)
                except Exception:
                    cpu = 0.0
                mem = 0.0
            gpu_util = vram = None
            if nv_dev and pynvml and _NV_OK:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(nv_dev)
                    memi = pynvml.nvmlDeviceGetMemoryInfo(nv_dev)
                    gpu_util = float(getattr(util, 'gpu', 0.0))
                    vram = float(getattr(memi, 'used', 0)) / (1024**2)
                except Exception:
                    gpu_util = None
                    vram = None
            self.samples.append(Sample(time.time(), cpu, mem, gpu_util, vram))
            time.sleep(self.interval_s)
