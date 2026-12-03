"""Device runners for the tuner: one executable per config (sharing the model's weights), timed calls, warm-up
(docs/autotuning.md "Measurement"). Mac: in-process, host wall time of synchronous calls. iPhone: the remote executor,
on-device times (RUN2), big inputs held as device tensors."""
from __future__ import annotations

import copy
import time
from typing import Callable

import numpy as np


class MacRunner:
    """make_model() -> CompiledModel (built once); inputs: call arguments. prepare(config) gives a handle per config:
    a shallow copy of the model with its own executable (set_options; weights shared by reference)."""

    def __init__(self, make_model: Callable[[], object], inputs: list):
        self.base = make_model()
        self.tuned = dict(self.base.options)
        self.inputs = inputs
        self.label = "mac"

    def prepare(self, config: dict):
        m = copy.copy(self.base)
        m._worker = None
        m.set_options({**self.tuned, **config})
        return m

    def time(self, handle, calls: int) -> list[float]:
        """Per call: the GPU busy time of its command buffers when the GPU ran any (2026-12-03: host wall time of a
        GPU op included its input / output copies -- the llama*_attn_prefill workloads ranked kernels +-5-9 % at
        random), else the host wall time (CPU workloads)."""
        from lokinfer import _lokinfer as C

        ts = []
        C.gpu_record_cb_times(True)
        try:
            for _ in range(calls):
                C.gpu_take_cb_times()
                t0 = time.perf_counter()
                handle(*self.inputs)
                C.gpu_sync()
                wall = time.perf_counter() - t0
                cbs = C.gpu_take_cb_times()
                ts.append(sum(e - s for s, e in cbs) if cbs else wall)
        finally:
            C.gpu_record_cb_times(False)
        return ts

    def warm(self, handle, seconds: float) -> None:
        end = time.perf_counter() + seconds
        handle(*self.inputs)
        while time.perf_counter() < end:
            handle(*self.inputs)

    def close(self) -> None:
        pass


class RemoteRunner:
    """The iPhone (or a lokinfer-serve): one loaded model per config, on-device times."""

    def __init__(self, make_model: Callable[[], object], inputs: list, udid: str | None = None, host: str | None = None):
        from .. import localconfig
        from ..prof.collect import _iphone_host
        from ..remote import RemoteDevice

        self.base = make_model()
        self.tuned = dict(self.base.options)
        h = host or _iphone_host(udid or localconfig.require("iphone_udid"))
        self.dev = RemoteDevice.connect(h, retries=8)
        self.label = "iphone"
        self.held = []
        self.inputs = []
        for a in inputs:
            a = a if isinstance(a, np.ndarray) else np.asarray(a)
            if a.nbytes >= (1 << 20):  # big inputs (KV caches) as device tensors, bound in place
                t = self.dev.alloc_tensor(a.dtype, a.shape)
                if a.any():
                    self.dev.write_tensor(t, a)
                self.held.append(t)
                a = t
            self.inputs.append(a)
        self.mids = []

    def prepare(self, config: dict):
        opts = {**self.tuned, **config}
        m = copy.copy(self.base)
        m._worker = None
        m.set_options(opts)
        mid = self.dev.load(m, options=opts)
        self.mids.append(mid)
        return mid

    def time(self, handle, calls: int) -> list[float]:
        return [t * 1e-9 for t in self.dev.run2(handle, self.inputs, return_outputs=False, warmup=0, iters=calls)[2]]

    def warm(self, handle, seconds: float) -> None:
        t = self.time(handle, 2)
        n = int(max(1, min(2000, seconds / max(min(t), 1e-5))))
        self.dev.run2(handle, self.inputs, return_outputs=False, warmup=n, iters=1)

    def close(self) -> None:
        for mid in self.mids:
            try:
                self.dev.free_model(mid)
            except Exception:  # noqa: BLE001 (best effort)
                pass
        for t in self.held:
            try:
                self.dev.free_tensor(t)
            except Exception:  # noqa: BLE001
                pass
        self.dev.close()


def make_runner(device: str, make_model, inputs, udid: str | None = None):
    if device in ("mac-gpu", "mac-cpu", "mac"):
        return MacRunner(make_model, inputs)
    if device in ("iphone-gpu", "iphone-cpu", "iphone"):
        return RemoteRunner(make_model, inputs, udid=udid)
    raise ValueError(f"unknown device {device}")
