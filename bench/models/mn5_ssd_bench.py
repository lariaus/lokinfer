"""MN5.7: SSD read throughput for expert streaming, on the folded expert file (~/.cache/lokinfer/mn5/experts.bin,
3,342,336-byte page-aligned slots). Uncached reads only: F_NOCACHE + read-ahead off on the descriptor, random slots
never read before in the run (the page cache would otherwise serve repeats).

Measures, per read size (whole slot / one half = up or down) and thread count:
- streaming GB/s over a fixed number of reads;
- batch latency: the decode pattern, B experts needed now (B = misses per token from bench/models/mn5_cache_sim.py),
  split over the threads, time until all landed.
Usage: python bench/models/mn5_ssd_bench.py [--threads 1 2 4 8 16] [--batch 50]"""
import argparse
import concurrent.futures as cf
import fcntl
import os
import time
from pathlib import Path

import numpy as np

SLOT = 3_342_336
F_RDAHEAD, F_NOCACHE = 45, 48
PATH = Path(os.environ.get("LOKINFER_MN5_DIR", Path.home() / ".cache" / "lokinfer" / "mn5")) / "experts.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--reads", type=int, default=256)
    a = ap.parse_args()
    fd = os.open(PATH, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    fcntl.fcntl(fd, F_RDAHEAD, 0)
    n_slots = os.fstat(fd).st_size // SLOT
    order = iter(np.random.default_rng(0).permutation(n_slots).tolist())  # every slot read at most once
    bufs = [bytearray(SLOT) for _ in range(max(a.threads))]

    def read(i, slot, size):
        n = os.preadv(fd, [memoryview(bufs[i])[:size]], slot * SLOT)
        assert n == size

    for size, label in ((SLOT, "slot 3.34 MB"), (SLOT // 2, "half 1.67 MB")):
        for nt in a.threads:
            with cf.ThreadPoolExecutor(nt) as ex:
                slots = [next(order) for _ in range(a.reads)]
                t0 = time.perf_counter()
                list(ex.map(lambda k: read(k % nt, slots[k], size), range(a.reads)))
                gbs = a.reads * size / (time.perf_counter() - t0) / 1e9
                lat = []
                for _ in range(5):
                    slots = [next(order) for _ in range(a.batch)]
                    t0 = time.perf_counter()
                    list(ex.map(lambda k: read(k % nt, slots[k], size), range(a.batch)))
                    lat.append(time.perf_counter() - t0)
            print(f"{label} threads {nt:>2}: {gbs:5.2f} GB/s, batch of {a.batch}: median "
                  f"{np.median(lat) * 1e3:6.1f} ms", flush=True)


if __name__ == "__main__":
    main()
