from __future__ import annotations

import hashlib
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GIB = 1024 ** 3


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def tree_hash(root: str = ROOT, sub: str = "src") -> str:
    h = hashlib.sha256()
    base = os.path.join(root, sub)
    for d, dirs, files in sorted(os.walk(base)):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__",))
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                h.update(os.path.relpath(p, root).encode())
                h.update(open(p, "rb").read())
    return h.hexdigest()


def code_head(root: str = ROOT) -> dict:
    """git の HEAD と作業ツリーの状態。repository の外では、src の木のハッシュを代わりに記録する。"""
    def git(*a):
        return subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, timeout=30)
    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode == 0 and os.path.realpath(top.stdout.strip()) == os.path.realpath(root):
            head = git("rev-parse", "HEAD").stdout.strip()
            dirty = bool(git("status", "--porcelain").stdout.strip())
            return dict(kind="git", head=head, dirty=dirty, src_tree_sha256=tree_hash(root))
    except Exception:
        pass
    return dict(kind="unversioned", head=None, dirty=None, src_tree_sha256=tree_hash(root))


def dependency_versions() -> dict:
    out = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(), machine=platform.machine())
    for name in ("numpy", "scipy", "sklearn"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = None
    out["mps_available"] = bool(torch.backends.mps.is_available())
    out["cuda_available"] = bool(torch.cuda.is_available())
    return out


def thread_info() -> dict:
    return dict(torch_num_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})


def _top_busy_percent() -> float:
    """top の最後の標本の、全 process の CPU 使用率 ( machine 全体に対する % )。user と sys の合計。"""
    import re
    txt = subprocess.run(["top", "-l", "2", "-s", "1", "-n", "0"], capture_output=True, text=True, timeout=30).stdout
    v = re.findall(r"CPU usage: ([\d.]+)% user, ([\d.]+)% sys", txt)
    return float(v[-1][0]) + float(v[-1][1])


class CpuSampler:
    """測定の間の、他の process の CPU 使用率 ( machine 全体に対する % ) を標本する。自分の process の CPU 時間を、top の合計から引く。"""

    def __init__(self, interval: float = 2.0) -> None:
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        ncpu = os.cpu_count() or 1
        while not self._stop.is_set():
            t0, c0 = time.perf_counter(), time.process_time()
            try:
                total = _top_busy_percent()
            except Exception:
                total = float("nan")
            own = 100.0 * (time.process_time() - c0) / max(1e-9, time.perf_counter() - t0) / ncpu
            self.samples.append(max(0.0, total - own))
            self._stop.wait(self.interval)

    def __enter__(self) -> "CpuSampler":
        self._thread.start()
        return self

    def __exit__(self, *a) -> None:
        self._stop.set()
        self._thread.join(timeout=40)

    def summary(self) -> dict:
        xs = [x for x in self.samples if x == x]
        return dict(n=len(xs), max=max(xs) if xs else float("nan"), mean=sum(xs) / len(xs) if xs else float("nan"))


class Phases:

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.seconds: dict[str, float] = {}
        self.rss_after: dict[str, int] = {}

    @contextmanager
    def phase(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t
            self.rss_after[name] = peak_rss_bytes()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def report(self) -> dict:
        return dict(seconds=dict(self.seconds), total_seconds=self.elapsed(), peak_rss_bytes=peak_rss_bytes(),
                    peak_rss_gib=peak_rss_bytes() / GIB, peak_rss_after_phase_bytes=dict(self.rss_after))


def environment_record(device: str) -> dict:
    return dict(code_head=code_head(), dependencies=dependency_versions(), threads=thread_info(), device=device)
