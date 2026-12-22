"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4 GGUF) on lokinfer, Mac GPU, experts streamed from the SSD
(docs/impl-notes/mn5-port-plan.md).

    m = Mn5(capacity=4096)                   # trunk resident (memory-mapped fold), expert slot pool on the GPU
    logits = m.forward(ids, pos)             # f32[1, V] for the last row; updates the GDP / DSA states
    toks = m.greedy(ids, 32)

The model does not fit in RAM (experts 47.9 GB): the trunk (5.4 GB, models/mn5/fold.py) stays resident; the routed
experts live in models/mn5/fold.py's experts.bin and a GPU slot pool of `cache_gb` holds the hot ones. Per MoE block
the router runs first (its input is the PRE-mixer residual), the host reads the ids, preads the missing experts into
free slots (LRU), then the block runs with a slot table. One graph per block (its weights are the graph's constants),
the router of each MoE block runs at the end of the previous block's graph (one host sync per MoE block). All graphs
are entries of one multi-entry model (one arena).

Basic variant (MN5.8): one plain op per reference step (models/mn5/reference_gguf.py); Q8_0 projections through the
existing Q8_0 GEMM; streams f32 [3, T, 3072].
"""
from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import fcntl
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.mn5 import fold as FOLD  # noqa: E402

EPS = 1e-5
TOPK = 2048
F_NOCACHE = 48  # fcntl: bypass the unified buffer cache (macOS)
# Total GPU allocation (trunk + expert pool + states + arena) to stay under. Measured on the M2 Max 32 GB (2026-12-20):
# past ~12.5 GB allocated, every command-buffer submit costs ~7 ms more in the kernel driver (the GPU idles between
# buffers; decode 190 -> 850 ms per token at 12.3 -> 13.3 GB; after a 1852-token prefill 12.2 GB was already slow:
# 820 ms, vs 101 ms at 10.8 GB). macOS exposes no value for it (iogpu.dynamic_lwm), so the budget is a measured
# constant with ~1 GB of margin; docs/big-models.md "GPU submit cliff".
GPU_BUDGET_GB = 11.0
READERS = 4
HOST_GB = 6.0  # host-RAM second expert level (exclusive): GPU pool + host = an ~11 GB LRU (sim: 88 -> 61 misses per token)
OTHER_GB = 0.6  # states + arena high-water mark (1024-token prefill chunk) + kernel side buffers, measured 0.55


def load_trunk() -> dict:
    """The fold's trunk arrays, memory-mapped, plus the packed projections (fold.pack()) when present."""
    sd = {}
    for d in (FOLD.fold() / "trunk", FOLD.ROOT / "packed"):
        if d.is_dir():
            sd.update({f[:-4]: np.load(d / f, mmap_mode="r") for f in os.listdir(d) if f.endswith(".npy") and ".tmp" not in f})
    return sd


class ExpertCache:
    """GPU slot pool + LRU map (MoE block index, expert) -> slot, filled by preads from experts.bin."""

    def __init__(self, n_slots: int, n_host: int = 0, cold_prefill: bool = True, pf_cold: bool = True,
                 host_lock: bool = False, pf_stage: int = 0, pf_ssd_min: float = 0.0, pin_moe: int = 0,
                 copy_pool: int = 0, pf_votes: int = 0):
        """n_slots GPU slots; n_host host-RAM slots: an exclusive second level (evicted GPU slots are copied there,
        hits are copied back instead of read from the SSD). cold_prefill (MN5 L3.6): experts loaded for a prefill (a
        begin() of > 1 row, and the prefetches it queues) go to the LRU end once their block is done, and prefill hits are
        not refreshed, so a prompt's sweep (~all 512 experts per block) does not flush the decode-hot set (session trace
        sim: equal decode hits, ~20 % fewer SSD reads for the next prompts; llama.cpp's cache skips large batches).
        pf_cold: a prefetched expert its block did not use goes to the LRU end at that block's begin() (decode
        prefetches were 28-32 % mispredicted, each one evicting a useful expert)."""
        import lokinfer as lk
        root = FOLD.fold()
        self.info = json.loads((root / "experts.json").read_text())
        self.n = n_slots
        self.pool = lk.from_numpy(np.zeros((n_slots, FOLD.SLOT), np.uint8), device="gpu", copy=True)
        buf = (ctypes.c_uint8 * (n_slots * FOLD.SLOT)).from_address(self.pool._t.data_ptr)
        self.view = memoryview(buf).cast("B")
        self.l1 = np.frombuffer(buf, np.uint8).reshape(n_slots, FOLD.SLOT)
        self.l2 = np.empty((n_host, FOLD.SLOT), np.uint8)  # pages appear on first use
        # host_lock (MN5 L3.9): mlock the host level so macOS never compresses / swaps it under memory pressure (a
        # swapped host hit costs a swap-in, and the swap traffic shares the SSD with the expert reads)
        self.locked = bool(host_lock and n_host) and ctypes.CDLL(None).mlock(
            ctypes.c_void_p(self.l2.ctypes.data), ctypes.c_size_t(self.l2.nbytes)) == 0
        self.map2: collections.OrderedDict = collections.OrderedDict()  # key -> (host slot, future of its demotion)
        self.free2 = list(range(n_host - 1, -1, -1))
        self.held2: list = []  # (host slot, promotion future): reusable once the copy is done
        self.fd = os.open(root / "experts.bin", os.O_RDONLY)
        fcntl.fcntl(self.fd, F_NOCACHE, 1)
        # 4 readers: the SSD saturates at ~6.6 GB/s with 2-4 (4.7 with one; bench/models/mn5_ssd_bench.py)
        self.readers = concurrent.futures.ThreadPoolExecutor(READERS)
        # copy_pool n (MN5 L3.10, off by default): host-level copies (demotions GPU -> host, promotions host -> GPU) on n
        # threads of their own instead of the SSD readers (12-21 component table: ~29 ms of copy time per decode token,
        # ~20 % of the readers' capacity, queued in front of SSD reads)
        self.copiers = concurrent.futures.ThreadPoolExecutor(copy_pool) if copy_pool else None
        # pf_votes k (MN5 L3.10, off by default): a multi-row (prefill) prefetch keeps only the experts that >= k rows
        # predict (12-21 component table: prefill read 27.9 GB vs llama.cpp ~23.5, ~1,100 prefetched experts per prompt
        # were never used; an expert many rows predict is almost surely used by one of them)
        self.pf_votes = pf_votes
        self.map: collections.OrderedDict = collections.OrderedDict()
        self.free = list(range(n_slots - 1, -1, -1))
        self.hits = self.misses = self.host_hits = 0
        self.ssd_loads = self.host_loads = 0  # slot fills by source (begin() misses + prefetches)
        self.read_s = 0.0
        self.inflight: dict = {}  # (block, expert) -> future of the job filling its GPU slot
        self.cur: tuple = (-1, set())  # the block whose slots the GPU may be reading: never evicted
        self.pf_reads = self.pf_used = 0
        self.pf_keys: set = set()  # prefetched, not yet asked for by begin()
        self.cold_prefill = cold_prefill
        self.pf_cold = pf_cold
        self.pf_wasted = 0
        # pf_stage (MN5 L3.10): N pool slots reserved as a speculation ring. A prefetch only fills a ring slot (never
        # evicts a cached expert; a host hit is copied, not moved); begin() promotes a ring entry its block uses by
        # swapping slots with the evicted victim (no copy); unused entries are dropped. Without it a wrong guess
        # evicted a useful expert: ~50 of 104 prefetches / token unused, +20 SSD reads / token vs no prefetch.
        self.pf_stage = pf_stage
        # pf_ssd_min (MN5 L3.10): a decode prefetch that would come from the SSD needs a predicted weight share >= this
        # (its weight / the sum of the 10 predicted weights); host-level prefetches are always made (a copy ~0.1 ms vs
        # an SSD read ~0.6 ms); 0 = every predicted expert
        self.pf_ssd_min = pf_ssd_min
        self.pf_skipped = 0
        # pin_moe (MN5 L3.10): every expert of the first N MoE blocks stays in pool slots of its own (loaded once, never
        # evicted or prefetched). MoE block 0 is never predicted (nothing runs before it) and its experts barely repeat
        # between tokens (overlap 0.08): its misses were ~3.8 SSD reads + 2.5 host copies / token, all exposed.
        self.pinned: dict = {}
        if pin_moe:
            jobs = []
            for mi in range(pin_moe):
                for e in range(self.info["n_expert"]):
                    sl = self.free.pop()
                    self.pinned[(mi, e)] = sl
                    jobs.append(self.readers.submit(self._job, sl, None, ("ssd", (mi * self.info["n_expert"] + e) * FOLD.SLOT, None)))
            for f in jobs:
                assert f.result() == FOLD.SLOT
        self.stage_free = [self.free.pop() for _ in range(min(pf_stage, max(0, n_slots - 64)))]
        self.stage_wait: list = []  # (slot, future): back to stage_free once the job writing / reading it is done
        self.staged: dict = {}  # key -> (ring slot, future)
        self.hostread: dict = {}  # host slot -> future of a ring copy reading it (its reuse waits for it)
        self.cold = False  # inside a prefill: loads are cold
        self.cold_keys: set = set()  # loaded cold, still at the MRU end: moved to the LRU end at the next begin()

    def _job(self, s: int, demote, src) -> int:
        """On a reader thread: copy GPU slot s to host slot demote[0] (after the job that last wrote that host slot),
        then fill s from the host slot src[1] (after its demotion job) or from the SSD at offset src[1]."""
        if demote is not None:
            for f in (demote[1] if isinstance(demote[1], tuple) else (demote[1],)):
                if f is not None:
                    f.result()
            np.copyto(self.l2[demote[0]], self.l1[s])
        if src[0] == "host":
            if src[2] is not None:
                src[2].result()
            np.copyto(self.l1[s], self.l2[src[1]])
            return FOLD.SLOT
        return os.preadv(self.fd, [self.view[s * FOLD.SLOT:(s + 1) * FOLD.SLOT]], src[1])

    def _load(self, k, keep_mi: int, keep: set):
        """Assigns a GPU slot to key k (a free one or the LRU victim, demoted to the host level) and submits the job
        filling it -> (slot, future), or None when every slot is needed or being filled."""
        vk = None
        if self.free:
            s = self.free.pop()
        else:
            for vk in self.map:
                if (vk[0] != keep_mi or vk[1] not in keep) and vk not in self.inflight:
                    break
            else:
                return None
            s = self.map.pop(vk)
            self.pf_keys.discard(vk)
        demote = None
        if vk is not None and len(self.l2):
            if not self.free2:  # release the host slots whose promotion copy is done
                self.free2 += [h for h, f in self.held2 if f.done()]
                self.held2 = [(h, f) for h, f in self.held2 if not f.done()]
            if self.free2:
                demote = (self.free2.pop(), None)
            elif self.map2:
                _, demote = self.map2.popitem(last=False)  # drop the host LRU; wait for its demotion copy
            if demote[0] in self.hostread:  # ... and for a ring copy still reading that host slot
                demote = (demote[0], (demote[1], self.hostread.pop(demote[0])))
        if k in self.map2:
            h, f = self.map2.pop(k)
            src = ("host", h, f)
            self.host_hits += 1
            self.host_loads += 1
        else:
            src = ("ssd", (k[0] * self.info["n_expert"] + k[1]) * FOLD.SLOT, None)
            self.ssd_loads += 1
        fut = self._submit(s, demote, src)
        if src[0] == "host":
            self.held2.append((src[1], fut))
        if demote is not None:
            self.map2[vk] = (demote[0], fut)
        self.map[k] = s
        self.inflight[k] = fut
        if self.cold:
            self.cold_keys.add(k)
        return s, fut

    def _demote(self, s: int, demote) -> int:
        for f in (demote[1] if isinstance(demote[1], tuple) else (demote[1],)):
            if f is not None:
                f.result()
        np.copyto(self.l2[demote[0]], self.l1[s])
        return 0

    def _submit(self, s: int, demote, src):
        """The job filling GPU slot s: on the readers, or with copy_pool the copies on the copiers and only the SSD read
        on a reader (chained after the demotion of the slot's old expert)."""
        if self.copiers is None:
            return self.readers.submit(self._job, s, demote, src)
        if src[0] == "host":
            return self.copiers.submit(self._job, s, demote, src)
        if demote is None:
            return self.readers.submit(self._job, s, None, src)
        out = concurrent.futures.Future()

        def done(g):
            e = g.exception()
            if e is not None:
                out.set_exception(e)
            else:
                out.set_result(g.result())

        def chain(d):
            e = d.exception()
            if e is not None:
                out.set_exception(e)
                return
            self.readers.submit(self._job, s, None, src).add_done_callback(done)
        self.copiers.submit(self._demote, s, demote).add_done_callback(chain)
        return out

    def slots(self, mi: int, ids: np.ndarray) -> np.ndarray:
        """Slot ids for the experts ids i32[T, 10] of MoE block mi (loading the missing ones)."""
        lut, pending = self.begin(mi, ids)
        self.finish(pending)
        return lut

    def finish(self, pending) -> None:
        """Waits for the reads begin() started."""
        import time
        t0 = time.perf_counter()
        for f in pending:
            assert f.result() == FOLD.SLOT
        self.read_s += time.perf_counter() - t0

    def _drop_done(self) -> None:
        for k in [k for k, f in self.inflight.items() if f.done()]:
            del self.inflight[k]

    def close(self):
        """Release the slot pool, the host level, the reader threads and the expert file (a second model may load next:
        never two copies in memory)."""
        self.readers.shutdown(wait=True)
        if self.copiers is not None:
            self.copiers.shutdown(wait=True)
        os.close(self.fd)
        self.map.clear()
        self.map2.clear()
        if self.locked:
            ctypes.CDLL(None).munlock(ctypes.c_void_p(self.l2.ctypes.data), ctypes.c_size_t(self.l2.nbytes))
        self.view = self.l1 = self.l2 = self.pool = None

    def begin(self, mi: int, ids: np.ndarray):
        """Assigns slots for the experts ids i32[T, 10] of MoE block mi and starts loading the missing ones on the reader
        threads -> (slot ids i32[T, 10], pending jobs for finish(), including prefetches of these experts still in
        flight). The slots are final at once; their contents are only after finish()."""
        self._drop_done()
        need = np.unique(ids)
        assert len(need) <= self.n, f"cache of {self.n} slots < {len(need)} experts needed by one block"
        keep = {int(e) for e in need}
        self.cur = (mi, keep)
        if self.cold_keys:  # the previous prefill block's loads become the first victims
            for k in [k for k in self.cold_keys if k[0] != mi or k[1] not in keep]:
                if k in self.map:
                    self.map.move_to_end(k, last=False)
                self.cold_keys.discard(k)
        self.cold = self.cold_prefill and ids.ndim == 2 and ids.shape[0] > 1
        if self.pf_cold:  # this block's mispredicted prefetches: the first victims (they evicted useful experts)
            for k in [k for k in self.pf_keys if k[0] == mi and k[1] not in keep]:
                self.pf_keys.discard(k)
                self.pf_wasted += 1
                if k in self.map:
                    self.map.move_to_end(k, last=False)
        out, pending = {}, []
        for e in keep:
            k = (mi, e)
            s = self.pinned.get(k)
            if s is not None:
                out[e] = s
                self.hits += 1
                continue
            s = self.map.get(k)
            if s is not None:
                if not self.cold:
                    self.map.move_to_end(k)
                self.hits += 1
                out[e] = s
                if k in self.pf_keys:
                    self.pf_keys.discard(k)
                    self.pf_used += 1
                f = self.inflight.get(k)
                if f is not None:
                    pending.append(f)
        for e in keep:
            if e in out or (mi, e) not in self.staged:
                continue
            out[e], f = self._promote((mi, e), mi, keep)
            pending.append(f)
        self._drop_staged()
        for e in keep:
            if e in out:
                continue
            self.misses += 1
            r = self._load((mi, e), mi, keep)
            assert r is not None, "every slot is needed or being read"
            out[e], f = r
            pending.append(f)
        lut = np.zeros(int(need.max()) + 1, np.int32)
        for e, s in out.items():
            lut[e] = s
        return lut[ids], pending

    def _reap_stage(self) -> None:
        done = [(s, f) for s, f in self.stage_wait if f is None or f.done()]
        self.stage_wait = [(s, f) for s, f in self.stage_wait if not (f is None or f.done())]
        self.stage_free += [s for s, _ in done]
        for h in [h for h, f in self.hostread.items() if f.done()]:
            del self.hostread[h]

    def _drop_staged(self) -> None:
        """Ring entries not promoted by this begin(): wasted guesses; their slots return once their jobs are done."""
        for k, (s, f) in self.staged.items():
            self.stage_wait.append((s, f))
            self.pf_wasted += 1
        self.staged.clear()

    def _promote(self, k, keep_mi: int, keep: set):
        """Ring entry k becomes a cache entry: it takes the ring slot; the evicted victim's slot (or a free one) joins
        the ring once its demotion copy is done. A host-sourced entry leaves the host level (levels stay exclusive)."""
        s, f = self.staged.pop(k)
        if self.free:
            self.stage_free.append(self.free.pop())
        else:
            for vk in self.map:
                if (vk[0] != keep_mi or vk[1] not in keep) and vk not in self.inflight:
                    break
            else:
                raise AssertionError("every slot is needed or being read")
            sv = self.map.pop(vk)
            self.pf_keys.discard(vk)
            fd = None
            if len(self.l2):
                if not self.free2:
                    self.free2 += [h for h, g in self.held2 if g.done()]
                    self.held2 = [(h, g) for h, g in self.held2 if not g.done()]
                demote = None
                if self.free2:
                    demote = (self.free2.pop(), None)
                elif self.map2:
                    _, demote = self.map2.popitem(last=False)
                    if demote[0] in self.hostread:
                        demote = (demote[0], (demote[1], self.hostread.pop(demote[0])))
                if demote is not None:
                    fd = self.readers.submit(self._copy_down, sv, demote)
                    self.map2[vk] = (demote[0], fd)
            self.stage_wait.append((sv, fd))
        if k in self.map2:
            h, _ = self.map2.pop(k)
            self.held2.append((h, f))  # free once the ring copy read it
        self.map[k] = s
        self.inflight[k] = f
        self.hits += 1
        self.pf_used += 1
        return s, f

    def _copy_down(self, s: int, demote) -> int:
        for f in (demote[1] if isinstance(demote[1], tuple) else (demote[1],)):
            if f is not None:
                f.result()
        np.copyto(self.l2[demote[0]], self.l1[s])
        return FOLD.SLOT

    def _stage(self, mi: int, ids: np.ndarray) -> None:
        self._reap_stage()
        for e in np.unique(ids).tolist():
            k = (mi, int(e))
            if k in self.map or k in self.staged or k in self.pinned:
                continue
            if not self.stage_free:
                return
            s = self.stage_free.pop()
            if k in self.map2:
                h, hf = self.map2[k]
                src = ("host", h, hf)
                self.host_loads += 1
            else:
                src = ("ssd", (k[0] * self.info["n_expert"] + k[1]) * FOLD.SLOT, None)
                self.ssd_loads += 1
            f = self.readers.submit(self._job, s, None, src)
            if src[0] == "host":
                self.hostread[src[1]] = f  # a demotion into this host slot waits for it
            self.staged[k] = (s, f)
            self.pf_reads += 1

    def prefetch(self, mi: int, ids: np.ndarray, w: np.ndarray | None = None) -> None:
        """Starts loading the predicted experts ids i32[T, 10] of MoE block mi (queued behind the current block's jobs);
        never evicts the current block's slots or a slot being filled. (12-21 measured, not kept: only the top 8 / 6
        picks, no prefill prefetch under 512 rows, also predicting the block after next: none lowered TPOT / TTFT.)"""
        if self.pf_stage:
            return self._stage(mi, ids)
        low = set()
        if self.pf_ssd_min and w is not None and ids.shape[0] == 1:
            share = w[0] / max(float(w[0].sum()), 1e-9)
            low = {int(e) for e, x in zip(ids[0], share) if x < self.pf_ssd_min}
        uniq, votes = np.unique(ids, return_counts=True)
        if self.pf_votes and ids.shape[0] > 1:
            uniq = uniq[votes >= self.pf_votes]
        for e in uniq.tolist():
            k = (mi, int(e))
            if k in self.map or k in self.pinned:
                continue
            if e in low and k not in self.map2:
                self.pf_skipped += 1
                continue
            if self._load(k, *self.cur) is None:
                return
            self.pf_reads += 1
            self.pf_keys.add(k)


# runtime settings of every MN5 graph (the L1 bench compiles its kernels with the same ones). gpu.early_commit 0: one
# command buffer per call (the ~70 small graph calls per token each pay the submit cost, which grows near the GPU
# allocation cliff: default early commit 178 buffers per token, 174 ms; one per call 70, 112 ms). f16.q8_tile_small
# 64x32@512: the 64x32 direct tile for Q8_0 GEMMs with N >= 512 (latent_down 768 x 3072 @ 512 rows 0.973 vs 32x32;
# narrow projections lost 17-33 % with it). f16.q8_splitk 1024 + f16.q8_splitk_small_n 128 (12-20, every Q8_0 L1 cell at
# 512 / 1024 rows raced in one process): split K when the tile grid has < 1024 threadgroups, and N <= 128 (alpha 24,
# beta 72, idx_k 128) on 32x32 tiles at any row count: alpha 0.95 -> 0.29, beta 0.81 -> 0.44, gdp_gate 0.97 -> 0.91,
# idx_qb 0.92 -> 0.87, dense_down 0.84 -> 0.78; only latent_up moved the other way (0.75 -> 0.79). f16.q80_sk_pf 1
# (12-20 23:30): full 64x64 split-K tiles prefetch the next K step into registers (bit-identical; every Q8_0 cell
# raced at 512 / 1024 rows -1.3..-2.6 %: gdp_gate 512 0.908 -> 0.889, latent_down 1024 0.915 -> 0.896); with it,
# f16.q8_splitk_smax 6 (latent_down 512: 8 slices 0.925 -> 6 slices 0.898; idx_qb 1024 0.842 -> 0.851, others equal).
# f16.q80_gemv 8x1s + f16.q8_gemv_small 4x4:8192 (12-21, decode GEMVs raced vs MLX quantized_matmul 8-bit, CHAIN 16):
# the subnormal two-chain decode everywhere; 4 simdgroups x 4 rows for N <= 8192 (gdp_gate 1536 x 3072 1.63 -> 0.77,
# latent_up 1.80 -> 0.95, latent_down 1.43 -> 0.86, gdp_out 1.22 -> 0.67); 8x1s keeps the 12288 / 16896-row ones
# (4x4s there +3 %). f16.q80_sk_pf 2 (12-21): + k-major weight staging in the split-K tiles (one 32-bit threadgroup
# load per B fragment pair; vs MLX, every split-K cell at 512 / 1024 equal or better: latent_down 1.053 -> 1.036,
# gdp_gate 1.016 -> 0.997, latent_up 1.016 -> 1.000, idx_qb 1024 1.061 -> 1.033). f16.q80_pt 1 (12-21): the same
# loop for aligned unsplit 64 x 64 tiles (gdp_qkv 512 5959 -> 5771 us, dense_up 512 4374 -> 4238, dsa_q 1024 -3.2 %).
# f16.q80_sk_s (12-21): measured K slices per shape (S 1-12 swept, uneven slices allowed, then 4 randomized rounds of
# current vs best; kept >= 1 % wins): dsa_k|v|idx_k 512 S3 270 -> 244 us, 1024 S4 498 -> 482; latent_up no split
# 311 -> 301 / 587 -> 564; dsa_o|shexp_down 512 S3 1513 -> 1461; idx_qb 1024 S5 403 -> 394; latent_down 512 S5
# 301 -> 298. The 30-core GPU holds 8 of these 128-thread tiles per core; the wave count alone did not predict S.
# (The N 640 [k | v | indexer k] entries went with that projection: it is part of the packed DSA GEMM since 12-21.)
# 512x512x3072:9 (12-21 05:50): idx_qb 512 in 9 K slices, 214.0 / 214.8 -> 210.3 / 210.9 us (two interleaved
# recordings, arm order reversed; vs MLX 0.913 -> 0.896 / 0.899)
MN5_SK_S = "512x3072x768:1,1024x3072x768:1,512x3072x4096:3,512x512x3072:9"
# f16.q8_t64x32 (12-21): gdp_out 1024 rows (N 3072, K 1536) and latent_up 1024 (K 768) on unsplit 64x32 tiles
# (the f16.q8_tile_small kernel): 1115 -> 1092 / 565 -> 552 us (3 randomized rounds); the other split cells lose
# 3-15 % on 64x32 (a prefetch + k-major 64x32 port was worse than this kernel).
# latent_up 512 (12-21 07:21, both arm orders): 64x32 unsplit 300.4 -> 291.8 us, vs MLX 0.971 -> 0.942.
# f16.q8_overlap 1 + f16.q8_splitk_direct 768:512 (12-21 07:11): N <= 768 at >= 512 rows (latent_down 768, idx_qb 512,
# both reading the normed x beside sibling projections) never split K, and those direct calls declare the shared
# scratch idle, so independent calls overlap instead of 2 dispatches + 2 barriers each (gpu_counts: 32 dispatches /
# 31 barriers per 16 calls). vs MLX, both arm orders: latent_down 512 1.039 / 0.982 -> 0.923 / 0.928, 1024 0.919 /
# 0.924 -> 0.866 / 0.841; idx_qb 512 0.897 / 0.901 -> 0.767 / 0.766, 1024 0.962 / 0.956 -> 0.872 / 0.872 (their old
# q80_sk_s entries 512x768x3072:5 and 1024x512x3072:5 removed); the 64x64 tile instead of 64x32 lost. vs llama.cpp
# (serialized repeats, no sibling to overlap) the direct path is slower: latent_down 512 0.878 -> 0.972, 1024 0.990
# -> 0.947, idx_qb 1024 0.820 -> 0.902, idx_qb 512 0.829 -> 0.915; the cell (vs its fastest reference) still improves
# everywhere but idx_qb 512 (0.896 -> 0.915), which keeps its 9 K slices (an explicit q80_sk_s entry now wins over
# f16.q8_splitk_direct). Level 2 judges the model: latent_down runs beside the shared-expert chain, idx_qb beside a
# small f32 projection only.
# f16.q8_gemv_short 2x4:768 (12-21): the decode GEMVs with K <= 768 (latent_up) split K over 2 simdgroups instead of
# 4 (4 x 32 lanes x 16 values = 2048 > K: 80 of 128 lanes idle): latent_up T 1 22.7 -> 19.9 us; K 1536 / 3072 keep 4x4.
# f16.q80_hy (12-21 08:20, both arm orders): the DP + split-K hybrid on gdp_out (N 3072, K 1536): 512 rows = 5 whole-K
# tile rows + 3 in 3 K slices 574.7 -> 555.9 us (vs MLX 0.944 -> 0.915); 1024 rows = 12 + 4 in 2 slices 1089.6 ->
# 1080.2 (0.928 -> 0.920; it replaces the 64x32 tiles there). No gain (both orders): latent_up 1024 12:2, shexp_up
# 512 5:2 / 1024 14:2, dsa 512 5:2; dense_up 512 6:2 order-dependent (+-1 %).
# latent_up 512 (12-21 10:12, both orders, on the lean tiles): 512x3072x768 5:3 284.9 -> 281.5 us (vs MLX 0.920 -> 0.909;
# with the residual 297.2 -> 293.1); 6:2 / 4:2 lost, 5:4 a tie; latent_up 1024 12:2 / 13:2 / 14:3 no gain.
# latent_up 1024 (12-21 10:56, both orders, with f16.q80_hy2): 1024x3072x768 14:3 538.3 -> 525.0 us (vs MLX 0.904 ->
# 0.882; 13:2 0.883, 14:2 0.896); serialized 543.9 -> 530.2 / 568.0 -> 546.2 (13:2 between). It lost before hy2 (69 GPRs).
MN5_HY = "512x3072x1536:5:3,1024x3072x1536:12:2,512x3072x768:5:3,1024x3072x768:14:3"
# f16.q80_pt 2 / f16.q80_sk_pf 3 (12-21 09:17, both arm orders): the Q8_0 64x64 pt / skpt / hybrid tiles on 32-bit
# offsets from the uniform bases (GPRs 71 / 72 / 73 -> 67 / 68 / 69: 6 resident tiles per core instead of 5): gdp_qkv
# 512 6333 -> 6080 us, dsa 512 1677 -> 1613, 1024 3273 -> 3140, shexp_up 512 1473 -> 1414, 1024 2903 -> 2786, gdp_out
# 512 556 -> 541, 1024 1080 -> 1057 (vs MLX 0.873 / 0.888 / 0.876 / 0.887 / 0.888 / 0.891 / 0.900).
# f16.q80_pt32 1 (12-21 09:36, both arm orders, both harnesses in one process each): the aligned 64x32 tiles on the
# lean loop (45 GPRs): latent_up 512 291.6 -> 284.9 us, 1024 551.0 -> 538.5 (vs MLX 0.942 -> 0.920, 0.925 -> 0.905),
# latent_down 512 267.3 -> 260.4 (MLX) / 328.5 -> 313.6 (serialized, vs llama.cpp 0.972 -> 0.929).
# f16.q80_hy2 1 (12-21 10:50, both arm orders, both harnesses): the hybrid as two barrier-free dispatches (whole-K tiles
# 67 GPRs, tail tiles on a (tiles_n, rows, S) grid 67; the one-kernel form carried both branches at 69 = 704 threads):
# gdp_out 512 542.2 -> 533.8 us, 1024 1057.3 -> 1033.4, latent_up 512 281.4 -> 276.3 (vs MLX 0.890 / 0.900 / 0.910 ->
# 0.877 / 0.880 / 0.892); serialized gdp_out 1024 1060 -> 1036, latent_up 512 304 -> 298.
# f16.q8_gemv_long 8x1:8192 (12-21 13:00, both arm orders): the decode GEMV with K >= 8192 (dense_down, K 12288) on 8
# simdgroups x 1 row instead of gemv_small's 4x4: 97.2 -> 95.2 / 97.6 -> 95.9 us (a 7-shape race: 8x1 first in both).
# f16.q80_sk_serial 512x768x3072:5 (12-21 12:50, both orders): latent_down 512 splits K only when its dispatch follows a
# barrier (nothing beside it): serialized 314 -> 287-290 us (vs llama.cpp 0.93 -> 0.85); beside independent calls it
# keeps the direct 64x32 tiles (MLX cell 0.906 vs 0.905, a tie). L2 check: in the model its input comes from the
# previous op (a barrier), so it splits there; judge it beside the shared-expert chain in the forward pass.
MN5_OPTIONS = {"gpu.early_commit": 0, "f16.q8_tile_small": "64x32@512", "f16.q8_splitk": 1024,
               "f16.q8_splitk_small_n": 128, "f16.q80_sk_pf": 3, "f16.q8_splitk_smax": 6, "f16.q80_pt": 2, "f16.q80_pt32": 1,
               "f16.q80_gemv": "8x1s", "f16.q8_gemv_small": "4x4:8192", "f16.q80_sk_s": MN5_SK_S,
               "f16.q8_gemv_short": "2x4:768", "f16.q8_t64x32": "1024x3072x1536,1024x3072x768,512x3072x768",
               "f16.q8_overlap": 1, "f16.q8_splitk_direct": "768:512", "f16.q80_hy": MN5_HY,
               "f16.q80_hy2": 1, "f16.q8_gemv_long": "8x1:8192",
               "f16.q80_sk_serial": "512x768x3072:5"}

class Mn5:
    def __init__(self, cache_gb: float | None = None, capacity: int = 4096, options: dict | None = None,
                 basic: bool = False, prefetch: bool = True, host_gb: float = HOST_GB, n_blocks: int | None = None,
                 resident: bool | None = None, layered_prefill: bool = True, cold_prefill: bool = True,
                 pf_cold: bool = True, host_lock: bool = False, pf_stage: int = 0, pf_ssd_min: float = 0.0,
                 pin_moe: int = 0, pf_first: int = 0, pf_read: bool = True,
                 copy_pool: int = 0, pf_votes: int = 0, export: bool = False, mix_shared: bool = False):
        """cache_gb: expert slot pool size; default = what fits GPU_BUDGET_GB next to the trunk. basic: the MN5.8
        basic kernels only (the correctness baseline). prefetch: read each MoE block's predicted experts while the
        previous block runs. host_gb: the host-RAM second expert level. n_blocks (Level 2, MN5.14): only the first n blocks
        then the head, as the layer-truncated GGUF llama.cpp runs (bench/models/mn5_truncate_gguf.py); the pool then
        holds every expert of those blocks (preload_experts(): no SSD read while timing). resident (default: on with
        n_blocks; opt only): every expert in GPU memory, one [512, slot] pool per MoE block in the expert file's own
        order (slot = expert id), so the GPU finds the experts itself: the whole forward pass is ONE graph with no host
        sync (the streaming path reads the router's ids on the host before each MoE block: 8 command buffers and ~1.4 ms
        of GPU idle per decode token on the 8-block file, MN5.14). cold_prefill / pf_cold: see ExpertCache (a prompt's
        expert sweep and mispredicted prefetches do not flush the decode-hot experts; MN5 L3.6). export (MN5 L3.8,
        models/mn5/export_text.py): build the graphs only, constants as GPU aliases of the memory-mapped fold files (no
        upload, no copy), no expert cache, the pool's slot count symbolic ("S": the C++ runner sizes it)."""
        self.basic = basic
        self.prefetch = prefetch and not basic
        self.pf_ssd_min = pf_ssd_min if self.prefetch else 0.0
        # pf_first k: decode predicts the first MoE block (layer 3, never predicted otherwise) from the embedding
        # stream in its own small graph and prefetches its top-k guesses while layers 0-2 run (one more submit per
        # token). 12-21 probe: recall 0.40, precision by rank 0.90 0.77 0.64 0.51 0.29 0.27 0.20 0.21 0.12 0.13.
        self.pf_first = int(pf_first) if self.prefetch else 0
        # pf_read (MN5 L3.10): the prediction reads the streams with the NEXT block's stream mix + norm (the input its
        # router will see, minus the layers in between) instead of this block's. Default on (12-21: rank precision +1..+6
        # pt, blocks 1-2 recall +0.11..+0.21 on answer-long AND held-out balanced; TPOT -3 %, wasted prefetches -14 %)
        self.pf_read = pf_read and self.prefetch
        # mix_shared (12-22): a MoE block's mixer graph also runs the FFN parts that do not need the routed experts
        # (hc_ffn_read, the shared expert, latent_down): mix_i(s, sc, pos, st) -> (s, shared, z), ffn_i(s, shared, z,
        # slots, ...). The C++ runner commits the mixer before it waits for the experts, so that GPU work fills the
        # wait (Megatron's shared-expert overlap); the same kernels in the same order: same bits. Streaming path only.
        self.mix_shared = bool(mix_shared)
        import lokinfer as lk
        from models.mn5 import reference_gguf as R
        self.lk = lk
        self.sd = load_trunk()
        self.export = export
        # one [beta | alpha] projection per GDP layer (vLLM's in_proj_ba; 2026-12-21 L1: one N = 96 GEMM instead of
        # N = 72 + N = 24, which lost to MLX's pair at 512 rows): rows concatenated once in host memory (0.3 MB per
        # layer); the separate halves leave the dict so no weight is uploaded twice
        # DSA layers (opt): one [q | k | v | indexer k] projection (N 4736) feeding the attention + the fused cache write
        if not basic:
            for k in [k for k in self.sd if k.endswith("indexer.attn_k.weight.q")]:
                pb = k[: -len("indexer.attn_k.weight.q")]
                if pb + "dsa_all.q" in self.sd:  # packed by the fold (models/mn5/fold.py pack(): memory-mapped)
                    for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.attn_k.weight"):
                        for e in (".q", ".s"):
                            self.sd.pop(pb + n + e)
                    continue
                for e in (".q", ".s"):
                    # then [q 4096 | k | v | indexer k] (N 4736 = 74 x 64; vLLM's fused_qkv_a_proj, 12-21): the
                    # attention reads the first 4096 columns, the cache write the last 640
                    self.sd[pb + "dsa_all" + e] = np.concatenate(
                        [self.sd.pop(pb + "attn_q.weight" + e)] +
                        [self.sd.pop(pb + n + e) for n in ("attn_k.weight", "attn_v.weight", "indexer.attn_k.weight")])
        for k in [k for k in self.sd if k.endswith("ssm_beta.weight.q")]:
            pb = k[: -len("ssm_beta.weight.q")]
            if not basic and pb + "gdp_all.q" in self.sd:  # packed by the fold
                for n in ("ssm_beta.weight", "ssm_alpha.weight", "gdp_qkv", "attn_gate.weight"):
                    for e in (".q", ".s"):
                        self.sd.pop(pb + n + e)
                continue
            for e in (".q", ".s"):
                self.sd[pb + "ssm_ba.weight" + e] = np.concatenate([self.sd.pop(pb + "ssm_beta.weight" + e),
                                                                    self.sd.pop(pb + "ssm_alpha.weight" + e)])
        # GDP layers (opt): one [qkv 16896 | beta 72 | alpha 24 | zero 32 | gate 1536] projection (N 18560; vLLM's
        # in_proj_qkvz + in_proj_ba in one): the gate (N 1536) and beta | alpha (N 96) GEMMs ride the big GEMM's
        # efficiency (12-21 L1: 6407 -> 6333 us at 512 rows). The 32 zero rows keep N a multiple of 64 (the aligned
        # GEMM path; N 18528 unpadded was 5 % SLOWER than the three GEMMs). The conv reads the first 16896 columns, the
        # recurrence beta | alpha at 16896, the gated norm the last 1536.
        if not basic:
            for k in [k for k in self.sd if k.endswith("gdp_qkv.q")]:
                pb = k[: -len("gdp_qkv.q")]
                if pb + "gdp_all.q" in self.sd:
                    continue
                for e in (".q", ".s"):
                    ba = self.sd.pop(pb + "ssm_ba.weight" + e)
                    self.sd[pb + "gdp_all" + e] = np.concatenate(
                        [self.sd.pop(pb + "gdp_qkv" + e), ba, np.zeros((32,) + ba.shape[1:], ba.dtype),
                         self.sd.pop(pb + "attn_gate.weight" + e)])
        if export:  # after the packing above: the packed arrays are the fold's memory-mapped files (fold.pack())
            from models import text_export as X
            X.alias_constants(self.sd)
        g = R.Weights().g
        meta = g.meta
        self.n_layer = int(meta["nemochonk.block_count"])
        if n_blocks is not None:
            self.n_layer = n_blocks
        self.head_kv = list(meta["nemochonk.attention.head_count_kv"])
        self.n_ff = list(meta["nemochonk.feed_forward_length"])
        self.n_ff_exp = list(meta["nemochonk.expert_feed_forward_length"])
        self.moe = [i for i in range(self.n_layer) if self.n_ff_exp[i]]
        self.moe_index = {b: i for i, b in enumerate(self.moe)}
        self.capacity = capacity
        self.options = {**MN5_OPTIONS, **(options or {})}
        self.resident = (n_blocks is not None if resident is None else resident) and not basic
        self.layered_prefill = layered_prefill  # prefill(): each block's experts read once per prompt (MN5 L3.7)
        self.pools = None
        self.cache = None
        if export:
            assert not self.resident and not basic
            from types import SimpleNamespace
            self.cache = SimpleNamespace(n=lk.Sym("S"), close=lambda: None)
        elif self.resident:  # one pool per MoE block, filled by preload_experts(); no slot cache
            self.pools = [lk.from_numpy(np.zeros((512, FOLD.SLOT), np.uint8), device="gpu", copy=True) for _ in self.moe]
        else:
            if n_blocks is not None:  # every expert of the kept blocks in the slot pool (the other blocks' trunk unused)
                cache_gb, host_gb = len(self.moe) * 512 * FOLD.SLOT / 1e9 + 1e-3, 0.0
            if cache_gb is None:
                cache_gb = GPU_BUDGET_GB - OTHER_GB - sum(np.asarray(v).nbytes for v in self.sd.values()) / 1e9
            self.cache = ExpertCache(max(64, int(cache_gb * 1e9) // FOLD.SLOT), int(host_gb * 1e9) // FOLD.SLOT,
                                     cold_prefill, pf_cold, host_lock, pf_stage, pf_ssd_min, pin_moe, copy_pool,
                                     pf_votes)
        self._c: dict = {}
        self._exe: dict = {}
        self._specs = None
        self.reset()
        self._build()

    def preload_experts(self) -> None:
        """Reads every expert of every MoE block into the pool (n_blocks mode: the pool holds them all, LRU never evicts).
        resident: each block's 512 experts are one contiguous range of the expert file, read straight into its pool."""
        if self.resident:
            fd = os.open(FOLD.fold() / "experts.bin", os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            try:
                for mi, pool in enumerate(self.pools):
                    n = 512 * FOLD.SLOT
                    view = memoryview((ctypes.c_uint8 * n).from_address(pool._t.data_ptr)).cast("B")
                    for o in range(0, n, 1 << 28):  # 256 MB reads
                        got = os.preadv(fd, [view[o:min(o + (1 << 28), n)]], mi * n + o)
                        assert got == min(1 << 28, n - o), "short read of the expert file"
            finally:
                os.close(fd)
            return
        assert self.cache.n >= len(self.moe) * 512, "pool smaller than the kept blocks' experts"
        for mi in range(len(self.moe)):
            self.cache.slots(mi, np.arange(512, dtype=np.int32).reshape(-1, 1))
        self.cache.hits = self.cache.misses = 0

    # --- state -------------------------------------------------------------------------------------------------------
    def reset(self):
        """A new sequence: zero recurrent (GDP) state; the DSA layers' KV tensors are kept when they exist (rows are
        positional: a prefill from position 0 writes row n before any causal read of it; MN5 L3.10: fresh zeroed
        [P, 640] tensors per DSA layer cost 4-5 ms per request)."""
        lk = self.lk
        old = getattr(self, "state", None) or {}
        self.state = {}
        for i in range(self.n_layer):
            if self.head_kv[i] != 0 and i in old and len(old[i]) == 3 and old[i][0].shape[0] == self.capacity:
                self.state[i] = old[i]
            elif self.head_kv[i] == 0:
                self.state[i] = (lk.from_numpy(np.zeros((1536, 128), np.float32), device="gpu", copy=True),
                                 lk.from_numpy(np.zeros((3, 16896), np.float16), device="gpu", copy=True))
            else:
                P = self.capacity
                self.state[i] = tuple(lk.from_numpy(np.zeros((P, w), np.float16), device="gpu", copy=True)
                                      for w in (256, 256, 128))

    def close(self):
        """Free the model's memory now (GPU pool, host expert level, state, constants) instead of at garbage collection."""
        if self.cache is not None:
            self.cache.close()
        self.pools = None
        self.state, self._exe, self._c, self.sd = {}, {}, {}, None

    def snapshot(self) -> dict:
        """Host copy of the recurrent state (GDP layers: state + conv window; ~21 MB). The DSA layers' KV rows are
        positional and need none: a later prefill from position n overwrites rows >= n before any causal read."""
        return {i: tuple(t.numpy().copy() for t in st) for i, st in self.state.items() if self.head_kv[i] == 0}

    def restore(self, snap: dict):
        lk = self.lk
        for i, arrs in snap.items():
            self.state[i] = tuple(lk.from_numpy(a, device="gpu", copy=True) for a in arrs)

    def c(self, key):
        if key not in self._c:
            a = self.sd[key]
            t = getattr(a, "_lk_dev_tensor", None)  # export: the alias of the memory-mapped file
            self._c[key] = t if t is not None else self.lk.from_numpy(np.asarray(a), device="gpu")
        return self._c[key]

    # --- graphs ------------------------------------------------------------------------------------------------------
    def _compile(self, key, fn, types):
        """While building: record the entry; afterwards: the compiled entry."""
        if self._specs is not None:
            self._specs[key] = (fn, types)
            return None
        return self._exe[key]

    @staticmethod
    def _entry_name(key) -> str:
        return key if isinstance(key, str) else f"{key[0]}_{key[1]}"

    def _build(self):
        """Every graph as one multi-entry model (docs/compiler.md "Multiple entry points"): one init, constants bound once
        and ONE arena pool for all ~70 graphs. Separate executables each held their own grow-only arena (the Q8_0 GEMM's
        f16 weight scratch is ~100 MB per block): 3.9 GB of arenas, which pushed the GPU allocation past the ~13 GB where
        every command-buffer submit turned slow (docs/big-models.md)."""
        self._specs = {}
        assert 0 not in self.moe_index
        self._segments()
        specs, self._specs = self._specs, None
        names = {self._entry_name(k): k for k in specs}
        m = self.lk.compile_multi({n: specs[k] for n, k in names.items()}, options=self.options)
        first = next(iter(names))
        self._exe = {k: (m if n == first else m.entry(n)) for n, k in names.items()}

    def _streams_t(self):
        lk = self.lk
        return lk.TensorType(lk.f32, [3, lk.Sym("T"), 3072])

    def _route(self, s, i):
        """Router of MoE block i from the streams entering it -> (ids on the CPU, weights, MoE input, predicted ids of the
        next MoE block on the CPU or None). The prediction runs the next block's router on this block's input (the
        residual moves little between two blocks): its experts are read while this block runs."""
        F = self.lk.ops.f16_gpu
        p = f"blk.{i}."
        if self.basic:
            sc = F.mn5_hc_read_f32_gpu(s, self.c(p + "hc_moe_read.weight"), self.c(p + "ffn_pre_exp_norm.weight"), EPS)
            ids, wts = F.mn5_router_f32_gpu(sc, self.c(p + "ffn_gate_inp.weight"), self.c(p + "exp_probs_b.bias"), 3.16)
        else:  # f32 router input (fewer near-tie flips), GEMV / MMA logits + one-simdgroup top-k
            sc, sc32 = F.mn5_hc_read2_f32_gpu(s, self.c(p + "hc_moe_read.weight"), self.c(p + "ffn_pre_exp_norm.weight"),
                                             EPS)
            ids, wts = F.mn5_router_opt_f32_gpu(sc32, self.c(p + "ffn_gate_inp.weight"), self.c(p + "exp_probs_b.bias"),
                                                3.16)
            nx = [j for j in sorted(self.moe_index) if j > i]
            if self.prefetch and nx:
                q = f"blk.{nx[0]}."
                if self.pf_read:
                    _, sc32 = F.mn5_hc_read2_f32_gpu(s, self.c(q + "hc_moe_read.weight"),
                                                     self.c(q + "ffn_pre_exp_norm.weight"), EPS)
                pred, pw = F.mn5_router_opt_f32_gpu(sc32, self.c(q + "ffn_gate_inp.weight"),
                                                    self.c(q + "exp_probs_b.bias"), 3.16)
                if self.pf_ssd_min:  # the predicted weights too: the cache gates SSD prefetches on them
                    return self.lk.ops.to_cpu(ids), wts, sc, self.lk.ops.to_cpu(pred), self.lk.ops.to_cpu(pw)
                return self.lk.ops.to_cpu(ids), wts, sc, self.lk.ops.to_cpu(pred)
        return self.lk.ops.to_cpu(ids), wts, sc, None

    def _q80(self, x, name):
        F = self.lk.ops.f16_gpu
        return F.gemm_q80_opt_f16_gpu(x, self.c(name + ".q"), self.c(name + ".s"))

    def _up_relu2c(self, x, name):
        """relu2c(x @ up^T): opt = one op (the activation in the GEMM's split-K reduce / tile epilogue, 12-21: dense_up
        and shexp_up 512 / 1024 -1.2..-1.7 % vs GEMM + activation); basic = the two MN5.8 ops."""
        F = self.lk.ops.f16_gpu
        if self.basic:
            return F.mn5_relu2c_f16_gpu(self._q80(x, name))
        return F.gemm_relu2c_q80_opt_f16_gpu(x, self.c(name + ".q"), self.c(name + ".s"))

    def _block(self, i):
        lk = self.lk
        F = lk.ops.f16_gpu
        p = f"blk.{i}."
        gdp = self.head_kv[i] == 0
        moe = bool(self.n_ff_exp[i])
        dense = bool(self.n_ff[i])
        T, P = lk.Sym("T"), self.capacity
        diag = {}
        for which in ("attn", "ffn"):
            k = p + f"hc_{which}_mix.weight"
            if k in self.sd:
                diag[which] = self.lk.from_numpy(np.ascontiguousarray(np.diag(np.asarray(self.sd[k]))).astype(np.float32),
                                                 device="gpu")

        def mixer(a, pos, st):
            if gdp:
                ssm, hist = st
                if self.basic:
                    y = F.gdn_conv_f16_gpu(self._q80(a, p + "gdp_qkv"), self.c(p + "ssm_conv1d.weight"), hist, pos)
                    ba = self._q80(a, p + "ssm_ba.weight")  # packed [beta | alpha] f16[T, 96]
                    z = self._q80(a, p + "attn_gate.weight")
                else:  # one packed f16[T, 18560] [qkv | beta | alpha | 0 | gate]: each consumer reads its columns
                    ba = z = self._q80(a, p + "gdp_all")
                    y = F.gdn_conv_f16_gpu(ba, self.c(p + "ssm_conv1d.weight"), hist, pos)
                o = F.mn5_gdp_rec_f16_gpu(y, ba, ba, self.c(p + "ssm_a.weight"), self.c(p + "ssm_dt.bias"), ssm, pos)
                n = F.mn5_gated_norm64_f16_gpu(o, z, self.c(p + "ssm_norm.weight"), EPS)
                return self._q80(n, p + "attn_output.weight")
            kc, vc, ikc = st
            q = self._q80(a, p + ("attn_q.weight" if self.basic else "dsa_all"))
            if self.basic:
                F.kv_write_f16_gpu(kc, vc, self._q80(a, p + "attn_k.weight"), self._q80(a, p + "attn_v.weight"), pos)
                ik = F.mn5_layernorm_f16_gpu(self._q80(a, p + "indexer.attn_k.weight"),
                                             self.c(p + "indexer.k_norm.weight"), self.c(p + "indexer.k_norm.bias"), 1e-6)
                F.mn5_rows_write_f16_gpu(ik, ikc, pos)
            else:  # packed [q | k | v | indexer k] + one fused write (k, v, LayerNorm(indexer k) into the caches)
                F.mn5_kvi_write_f16_gpu(q, self.c(p + "indexer.k_norm.weight"),
                                        self.c(p + "indexer.k_norm.bias"), kc, vc, ikc, pos, 1e-6)
            qn = F.mn5_layernorm_f16_gpu(a, self.c(p + "indexer.q_norm.weight"), self.c(p + "indexer.q_norm.bias"), 1e-6)
            qi = self._q80(qn, p + "indexer.attn_q_b.weight")
            w = F.mn5_gemm_f32w_gpu(a, self.c(p + "indexer.proj.weight"))
            idx = F.mn5_indexer_topk_f16_gpu if self.basic else F.mn5_indexer_topk_opt_f16_gpu
            sel = idx(qi, w, ikc, pos, topk=TOPK, wscale=1.0 / 512 ** 0.5)
            att = F.mn5_dsa_attn_f16_gpu if self.basic else F.mn5_dsa_attn_opt_f16_gpu
            return self._q80(att(q, kc, vc, sel), p + "attn_output.weight")

        def pre_experts(s, sc):  # the MoE FFN's work that does not need the routed experts
            f = F.mn5_hc_read_f32_gpu(s, self.c(p + "hc_ffn_read.weight"), self.c(p + "ffn_norm.weight"), EPS)
            shared = self._q80(self._up_relu2c(f, p + "ffn_up_shexp.weight"), p + "ffn_down_shexp.weight")
            return shared, self._q80(sc, p + "ffn_latent_down.weight")

        def mix(s, pos, st, sc=None):
            a = F.mn5_hc_read_f32_gpu(s, self.c(p + "hc_attn_read.weight"), self.c(p + "attn_norm.weight"), EPS)
            s = F.mn5_hc_write_f32_gpu(s, diag["attn"], self.c(p + "hc_attn_write.weight"), mixer(a, pos, st))
            if sc is None:
                return s
            return (s, *pre_experts(s, sc))

        def ffn(s, sc=None, slots=None, wts=None, pool=None, eids=None, pre=None):
            if not (dense or moe):
                return s
            if dense:
                f = F.mn5_hc_read_f32_gpu(s, self.c(p + "hc_ffn_read.weight"), self.c(p + "ffn_norm.weight"), EPS)
                u = self._q80(self._up_relu2c(f, p + "ffn_up.weight"), p + "ffn_down.weight")
            else:
                shared, z = pre if pre is not None else pre_experts(s, sc)
                sl = slots if self.resident else lk.ops.to_gpu(slots)
                if self.basic:
                    y = F.mn5_moe_down_f16_gpu(F.mn5_moe_up_f16_gpu(z, pool, sl), pool, sl, wts)
                else:  # decode kernels at T <= 8, rows grouped by expert above (prefill)
                    y = F.mn5_moe_experts_opt_f16_gpu(z, pool, eids if self.resident else lk.ops.to_gpu(eids), sl, wts)
                lat = F.mn5_rmsnorm_f32in_gpu(y, self.c(p + "ffn_routed_norm.weight"), EPS)
                u = F.gemm_add_q80_opt_f16_gpu(lat, self.c(p + "ffn_latent_up.weight.q"),
                                               self.c(p + "ffn_latent_up.weight.s"), shared)
            return F.mn5_hc_write_f32_gpu(s, diag["ffn"], self.c(p + "hc_ffn_write.weight"), u)

        if gdp:
            st_types = [lk.MutableType(lk.f32, [1536, 128]), lk.MutableType(lk.f16, [3, 16896])]
        else:
            st_types = [lk.MutableType(lk.f16, [P, 256]), lk.MutableType(lk.f16, [P, 256]), lk.MutableType(lk.f16, [P, 128])]
        return mix, ffn, st_types

    def _segments(self):
        """The graphs between host syncs. A host sync is needed only before a MoE block's experts (slot table), so:
        "start" = embedding + the leading non-MoE blocks + the first router; per MoE block i, ("mix", i) = its mixer (run
        while its experts are read) and ("ffn", i) = its FFN + the following non-MoE blocks + the next router (or the
        head). 57 calls per token instead of one per block (each call pays a command-buffer submit)."""
        lk = self.lk
        F = lk.ops.f16_gpu
        T = lk.Sym("T")
        parts = {i: self._block(i) for i in range(self.n_layer)}
        moe = sorted(self.moe_index)
        self._absorb = {}  # segment -> the non-MoE blocks it runs after its own work
        if self.resident:
            self._segment_resident(parts)
            return

        def run_from(j0):
            blocks = []
            j = j0
            while j < self.n_layer and j not in self.moe_index:
                blocks.append(j)
                j += 1
            return blocks, (j if j < self.n_layer else None)

        def tail(s, pos, sts, blocks, nxt):
            for j, st in zip(blocks, sts):
                mix, ffn, _ = parts[j]
                s = ffn(mix(s, pos, st))
            if nxt is not None:
                return (s, *[x for x in self._route(s, nxt) if x is not None])
            h = F.mn5_hc_read_f32_gpu(s, self.c("hc_head_read.weight"), self.c("output_norm.weight"), EPS)
            return lk.ops.to_cpu(F.lm_head_last_q80_opt_f16_gpu(h, self.c("output.weight.q"), self.c("output.weight.s")))

        def grouped(blocks, flat):
            out, k = [], 0
            for j in blocks:
                n = len(parts[j][2])
                out.append(flat[k:k + n])
                k += n
            return out

        def st_types(blocks):
            return [t for j in blocks for t in parts[j][2]]

        pos_t = lk.TensorType(lk.i64, [1])
        blocks, nxt = run_from(0)
        self._absorb["start"] = blocks

        def start(ids, pos, *flat, blocks=blocks, nxt=nxt):
            x = F.embedding_q80_opt_f16_gpu(lk.ops.to_gpu(ids), self.c("token_embd.weight.q"), self.c("token_embd.weight.s"))
            return tail(F.mn5_hc_init_f32_gpu(x), pos, grouped(blocks, flat), blocks, nxt)
        self._compile("start", start, [lk.TensorType(lk.i64, [T]), pos_t] + st_types(blocks))
        if self.pf_first:  # decode: the first MoE block's prediction before the leading non-MoE blocks run (MN5 L3.10)
            j0 = moe[0]

            def embed(ids):
                x = F.embedding_q80_opt_f16_gpu(lk.ops.to_gpu(ids), self.c("token_embd.weight.q"),
                                                self.c("token_embd.weight.s"))
                s0 = F.mn5_hc_init_f32_gpu(x)
                _, sc32 = F.mn5_hc_read2_f32_gpu(s0, self.c(f"blk.{j0}.hc_moe_read.weight"),
                                                 self.c(f"blk.{j0}.ffn_pre_exp_norm.weight"), EPS)
                pred, pw = F.mn5_router_opt_f32_gpu(sc32, self.c(f"blk.{j0}.ffn_gate_inp.weight"),
                                                    self.c(f"blk.{j0}.exp_probs_b.bias"), 3.16)
                return s0, lk.ops.to_cpu(pred), lk.ops.to_cpu(pw)
            self._compile("embed", embed, [lk.TensorType(lk.i64, [T])])

            def start2(s0, pos, *flat, blocks=blocks, nxt=nxt):
                return tail(s0, pos, grouped(blocks, flat), blocks, nxt)
            self._compile("start2", start2, [lk.TensorType(lk.f32, [3, T, 3072]), pos_t] + st_types(blocks))
        for i in moe:
            mix_i, ffn_i, sti = parts[i]
            if self.mix_shared:  # (s, sc, pos, st) -> (s, shared, z); see __init__
                self._compile(("mix", i), lambda s, sc, pos, *st, mix_i=mix_i: mix_i(s, pos, st, sc),
                              [self._streams_t(), lk.TensorType(lk.f16, [T, 3072]), pos_t] + sti)
            else:
                self._compile(("mix", i), lambda s, pos, *st, mix_i=mix_i: mix_i(s, pos, st),
                              [self._streams_t(), pos_t] + sti)
            blocks, nxt = run_from(i + 1)
            self._absorb[("ffn", i)] = blocks
            rest = [lk.TensorType(lk.i32, [T, 10]), lk.TensorType(lk.f32, [T, 10]),
                    lk.TensorType(lk.u8, [self.cache.n, FOLD.SLOT]), lk.TensorType(lk.i32, [T, 10]), pos_t]
            if self.mix_shared:
                def ffn_seg(s, shared, z, slots, wts, pool, eids, pos, *flat, ffn_i=ffn_i, blocks=blocks, nxt=nxt):
                    return tail(ffn_i(s, None, slots, wts, pool, eids, pre=(shared, z)), pos, grouped(blocks, flat),
                                blocks, nxt)
                self._compile(("ffn", i), ffn_seg, [self._streams_t(), lk.TensorType(lk.f16, [T, 3072]),
                                                   lk.TensorType(lk.f16, [T, 768])] + rest + st_types(blocks))
            else:
                def ffn_seg(s, sc, slots, wts, pool, eids, pos, *flat, ffn_i=ffn_i, blocks=blocks, nxt=nxt):
                    return tail(ffn_i(s, sc, slots, wts, pool, eids), pos, grouped(blocks, flat), blocks, nxt)
                self._compile(("ffn", i), ffn_seg, [self._streams_t(), lk.TensorType(lk.f16, [T, 3072])] + rest
                              + st_types(blocks))

    # --- running -------------------------------------------------------------------------------------------------------
    def _segment_resident(self, parts):
        """resident: the whole forward pass as one graph "fwd" (ids, pos, every block's state, one expert pool per MoE
        block) -> the last row's logits. The router's ids stay on the GPU and index the block's own pool (slot = id)."""
        lk = self.lk
        F = lk.ops.f16_gpu
        T = lk.Sym("T")
        blocks = list(range(self.n_layer))
        self._absorb["fwd"] = blocks
        n_st = [len(parts[j][2]) for j in blocks]
        n_moe = len(self.moe)

        def fwd(ids, pos, *flat):
            sts, k = [], 0
            for n in n_st:
                sts.append(flat[k:k + n])
                k += n
            pools = flat[k:k + n_moe]
            s = F.mn5_hc_init_f32_gpu(F.embedding_q80_opt_f16_gpu(lk.ops.to_gpu(ids), self.c("token_embd.weight.q"),
                                                                  self.c("token_embd.weight.s")))
            for j in blocks:
                mix, ffn, _ = parts[j]
                if j in self.moe_index:
                    p = f"blk.{j}."
                    sc, sc32 = F.mn5_hc_read2_f32_gpu(s, self.c(p + "hc_moe_read.weight"),
                                                     self.c(p + "ffn_pre_exp_norm.weight"), EPS)
                    eids, wts = F.mn5_router_opt_f32_gpu(sc32, self.c(p + "ffn_gate_inp.weight"),
                                                         self.c(p + "exp_probs_b.bias"), 3.16)
                    s = ffn(mix(s, pos, sts[j]), sc, eids, wts, pools[self.moe_index[j]], eids)
                else:
                    s = ffn(mix(s, pos, sts[j]))
            h = F.mn5_hc_read_f32_gpu(s, self.c("hc_head_read.weight"), self.c("output_norm.weight"), EPS)
            return lk.ops.to_cpu(F.lm_head_last_q80_opt_f16_gpu(h, self.c("output.weight.q"), self.c("output.weight.s")))
        self._compile("fwd", fwd, [lk.TensorType(lk.i64, [T]), lk.TensorType(lk.i64, [1])]
                      + [t for j in blocks for t in parts[j][2]]
                      + [lk.TensorType(lk.u8, [512, FOLD.SLOT]) for _ in self.moe])

    def _states(self, key):
        return [t for j in self._absorb[key] for t in self.state[j]]

    def forward(self, ids: np.ndarray, pos: int) -> np.ndarray:
        """ids i64[T] at positions pos .. pos + T - 1 -> f32[1, V] logits of the last row."""
        lk = self.lk
        ids = np.asarray(ids, np.int64)
        assert pos + len(ids) <= self.capacity, "context capacity exceeded"
        p = lk.from_numpy(np.array([pos], np.int64))
        if self.resident:
            return self._exe["fwd"](lk.from_numpy(ids), p, *self._states("fwd"), *self.pools).numpy()
        if self.pf_first and len(ids) == 1:
            s0, p0, w0 = self._exe["embed"](lk.from_numpy(ids))
            p0, w0 = p0.numpy(), w0.numpy()
            top = np.argsort(-w0[0])[:self.pf_first]  # ranks 5-10 of this early guess are mostly wrong (12-21 probe)
            self.cache.prefetch(0, p0[:, top], w0[:, top])
            s, ids_t, wts, sc, *pred = self._exe["start2"](s0, p, *self._states("start"))
        else:
            s, ids_t, wts, sc, *pred = self._exe["start"](lk.from_numpy(ids), p, *self._states("start"))
        out = None
        for i in sorted(self.moe_index):
            mi = self.moe_index[i]
            slots, pending = self.cache.begin(mi, ids_t.numpy())
            if pred:
                self.cache.prefetch(mi + 1, pred[0].numpy(), pred[1].numpy() if len(pred) > 1 else None)
            if self.mix_shared:
                s, shared, z = self._exe[("mix", i)](s, sc, p, *self.state[i])
                self.cache.finish(pending)
                out = self._exe[("ffn", i)](s, shared, z, lk.from_numpy(slots), wts, self.cache.pool, ids_t, p,
                                             *self._states(("ffn", i)))
            else:
                s = self._exe[("mix", i)](s, p, *self.state[i])  # releases the GIL: the reads progress meanwhile
                self.cache.finish(pending)
                out = self._exe[("ffn", i)](s, sc, lk.from_numpy(slots), wts, self.cache.pool, ids_t, p,
                                             *self._states(("ffn", i)))
            if isinstance(out, (tuple, list)):
                s, ids_t, wts, sc, *pred = out
        return out.numpy()

    def prefill(self, ids: np.ndarray, pos: int, chunk: int = 1024) -> np.ndarray:
        """ids i64[T] at pos .. pos + T - 1 in chunks of <= `chunk` rows, LAYER-MAJOR (MN5 L3.7): every chunk goes
        through MoE block i before any chunk enters block i + 1, so each block's experts (the union of every chunk's
        picks) are read once per prompt instead of once per chunk (a 1024-row chunk routes to ~all 512 experts of each
        of the 28 MoE blocks: ~48 GB re-read per chunk). The block's reads start before its mixer runs over every chunk
        (they overlap it). Per block the chunks run in order, so the GDP state and the DSA KV see the same sequence as
        chunked prefill: the same logits. -> f32[1, V] logits of the last row. layered_prefill False / resident / one
        chunk: chunk by chunk through forward()."""
        ids = np.asarray(ids, np.int64)
        if self.resident or not self.layered_prefill or len(ids) <= chunk:
            logits = None
            for s in range(0, len(ids), chunk):
                logits = self.forward(ids[s:s + chunk], pos + s)
            return logits
        lk = self.lk
        assert pos + len(ids) <= self.capacity, "context capacity exceeded"
        starts = list(range(0, len(ids), chunk))
        ps = [lk.from_numpy(np.array([pos + s], np.int64)) for s in starts]
        outs = [self._exe["start"](lk.from_numpy(ids[s:s + chunk]), p, *self._states("start")) for s, p in zip(starts, ps)]
        for i in sorted(self.moe_index):
            mi = self.moe_index[i]
            eids = [o[1].numpy() for o in outs]
            slots, pending = self.cache.begin(mi, np.concatenate(eids))
            if len(outs[0]) > 4:  # predicted ids of the next MoE block
                self.cache.prefetch(mi + 1, np.concatenate([o[4].numpy() for o in outs]))
            if self.mix_shared:  # mixed = (s, shared, z) per chunk
                mixed = [self._exe[("mix", i)](o[0], o[3], p, *self.state[i]) for o, p in zip(outs, ps)]
            else:
                mixed = [(self._exe[("mix", i)](o[0], p, *self.state[i]), o[3]) for o, p in zip(outs, ps)]
            self.cache.finish(pending)
            cut = np.cumsum([len(e) for e in eids])[:-1]
            outs = [self._exe[("ffn", i)](*sm, lk.from_numpy(np.ascontiguousarray(sl)), o[2], self.cache.pool,
                                           o[1], p, *self._states(("ffn", i)))
                    for o, sm, p, sl in zip(outs, mixed, ps, np.split(slots, cut))]
        return outs[-1].numpy()

    def greedy(self, ids, max_new: int, chunk: int = 1024, eos=(2,)) -> list[int]:
        ids = np.asarray(ids, np.int64)
        logits = None
        for s in range(0, len(ids), chunk):
            logits = self.forward(ids[s:s + chunk], s)
        toks, pos = [], len(ids)
        while True:
            tok = int(np.argmax(logits[-1]))
            toks.append(tok)
            if tok in eos or len(toks) >= max_new:
                return toks
            logits = self.forward(np.array([tok]), pos)
            pos += 1
