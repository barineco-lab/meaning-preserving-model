"""デバイスの設定。CPU は 1 thread、MPS は float32 ( 第 8.3 節 )。比較条件と実行の間でデバイスを混ぜない。"""
from __future__ import annotations

import torch

from ..model.model import set_default_device

DEVICES = ("cpu", "mps")


class DeviceUnavailable(Exception):
    def __init__(self, op: str, source: str, condition: str, evidence):
        super().__init__(f"{op}: {source}: {condition}: {evidence!r}")
        self.op, self.source, self.condition, self.evidence = op, source, condition, evidence


def setup(device: str) -> torch.device:
    if device not in DEVICES:
        raise DeviceUnavailable("setup", "device", f"{DEVICES} のいずれか", device)
    if device == "mps" and not torch.backends.mps.is_available():
        raise DeviceUnavailable("setup", "mps", "MPS が使えること", torch.backends.mps.is_available())
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.set_default_dtype(torch.float32)
    dev = torch.device(device)
    set_default_device(dev)
    return dev


def sync(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.synchronize()
