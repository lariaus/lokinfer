"""Model registry for the profilers: the same models, cases and inputs as the benches (bench/models/*), so a profile
explains a dashboard number. Each target builds the lokinfer graph for a device ("cpu" / "gpu") and, for prof-torch,
the PyTorch reference on "cpu" / "mps".

A saved .lkm can be profiled too (`target_for("path/to/model.lkm")`); its inputs come from an .npz (`--inputs`).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # the repo (python/lokinfer/prof -> repo)


def _repo_on_path() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


# The host the next build is for ("mac" / "iphone"), set by the collectors before tgt.build(): models with tuned
# runtime settings per device (models/<model>/runtime_options.json) pick theirs with it.
HOST = "mac"


@dataclass
class Target:
    name: str  # registry key ("kokoro") or the .lkm path
    title: str  # dashboard model name ("Kokoro-82M")
    cases: list[str]
    default_case: str
    inputs: Callable[[str], list]  # case -> lokinfer call arguments (numpy arrays / scalars)
    build: Callable[[str], object]  # device "cpu" | "gpu" -> lokinfer CompiledModel
    torch: Callable[[str], Callable[[str], Callable[[], object]]] | None = None  # device -> case -> zero-arg call
    notes: dict = field(default_factory=dict)

    def remote_inputs(self, case: str) -> list:
        """Inputs for the remote executor: every argument as a numpy array (scalars as 0-d arrays)."""
        out = []
        for a in self.inputs(case):
            if isinstance(a, np.ndarray):
                out.append(a)
            elif isinstance(a, (bool, np.bool_)):
                out.append(np.array(a, np.bool_))
            elif isinstance(a, (int, np.integer)):
                out.append(np.array(a, np.int64))
            elif isinstance(a, (float, np.floating)):
                out.append(np.array(a, np.float32))
            else:
                out.append(np.asarray(a))
        return out


def _rng_img(n: int, c: int = 3, h: int = 224, w: int = 224) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((n, c, h, w)).astype(np.float32)


def _cached(fn):
    box = {}

    def get(*a):
        if a not in box:
            box[a] = fn(*a)
        return box[a]

    return get


# ----------------------------------------------------------------------------------------------------------- Kokoro

def _kokoro() -> Target:
    _repo_on_path()

    @_cached
    def ref():
        from models.kokoro import reference as R

        return R

    @_cached
    def weights():
        from models.kokoro import model as K

        return K.fold_weights(ref().load_model())

    def inputs(case):
        c = ref().load_case(case)
        ids = np.concatenate([[0], c["ids"], [0]]).astype(np.int64)
        return [ids, np.asarray(c["ref_s"], np.float32), np.float32(c["speed"]), 0]

    def build(device):
        from models.kokoro import model as K

        return K.build(weights(), gpu=(device == "gpu"))

    def torch(device):
        import importlib.util

        import torch as T
        from kokoro.model import KModel

        spec = importlib.util.spec_from_file_location("_lk_bench_kokoro", ROOT / "bench" / "models" / "bench_kokoro.py")
        sys.path.insert(0, str(ROOT / "bench"))
        bk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bk)  # english-practice's exact infer() math (torch_infer)
        snap = ref().snapshot_dir()
        model = ref().load_model() if device == "cpu" else KModel(
            config=str(snap / "config.json"), model=str(snap / "kokoro-v1_0.pth")).to(device).eval()
        T.manual_seed(0)
        return lambda case: bk.torch_infer(model, ref().load_case(case), device)

    # Default case: app59f, the median sentence of the real workload (models/kokoro/reference.py REAL_TEXTS).
    return Target("kokoro", "Kokoro-82M", ["word", "real28", "app47f", "app47m", "app59f", "app59m", "app71f", "app71m",
                                           "s6f", "s6m", "s9f", "s9m", "real117", "s20f", "s20m", "s28f", "rand510",
                                           "app59_nicole", "app59_emma", "app59_fenrir"],
                  "app59f", inputs, build, torch)


# ----------------------------------------------------------------------------------------------- the other models

def _mnist() -> Target:
    _repo_on_path()

    @_cached
    def tref():
        from models import mnist_mlp

        return mnist_mlp.torch_reference()

    def inputs(case):
        b = int(case.split("=")[1])
        return [np.random.default_rng(b).random((b, 1, 28, 28)).astype(np.float32)]

    def build(device):
        from models import mnist_mlp

        return mnist_mlp.build(mnist_mlp.weights_from_torch(tref()), "gpu" if device == "gpu" else "cpu")

    def torch(device):
        import torch as T

        m = tref().to(device)
        return lambda case: (lambda x=T.from_numpy(inputs(case)[0]).to(device): m(x))

    return Target("mnist", "MNIST MLP", ["B=1", "B=64", "B=1024"], "B=64", inputs, build, torch)


def _vision(name: str) -> Target:
    _repo_on_path()

    @_cached
    def tref():
        from models import mobilenet_v2, resnet18

        return (resnet18 if name == "resnet18" else mobilenet_v2).torch_reference()

    def inputs(case):
        return [_rng_img(int(case.split()[0].split("=")[1]))]

    def build(device):
        from models import mobilenet_v2, resnet18

        if name == "resnet18":
            w = resnet18.fold_weights(tref())
            return resnet18.build_gpu(w) if device == "gpu" else resnet18.build(w)
        return mobilenet_v2.build(mobilenet_v2.fold_weights(tref()), device=device)

    def torch(device):
        import torch as T

        m = tref().to(device)
        return lambda case: (lambda x=T.from_numpy(inputs(case)[0]).to(device): m(x))

    title = "ResNet-18" if name == "resnet18" else "MobileNetV2"
    return Target(name, title, ["N=1 224x224", "N=8 224x224"], "N=1 224x224", inputs, build, torch)


def _dcgan(which: str) -> Target:
    _repo_on_path()

    @_cached
    def tref():
        from models import dcgan

        return dcgan.torch_reference()

    def inputs(case):
        n = int(case.split("=")[1])
        rng = np.random.default_rng(0)
        if which == "g":
            return [rng.standard_normal((n, 100, 1, 1)).astype(np.float32)]
        return [np.tanh(rng.standard_normal((n, 3, 64, 64))).astype(np.float32)]

    def build(device):
        from models import dcgan

        g, d = tref()
        if which == "g":
            return dcgan.build_generator(dcgan.fold_generator(g), device=device)
        return dcgan.build_discriminator(dcgan.fold_discriminator(d), device=device)

    def torch(device):
        import torch as T

        m = tref()[0 if which == "g" else 1].to(device)
        return lambda case: (lambda x=T.from_numpy(inputs(case)[0]).to(device): m(x))

    return Target(f"dcgan_{which}", f"DCGAN {which.upper()}", ["N=1", "N=64"], "N=1", inputs, build, torch)


def _gpt2() -> Target:
    _repo_on_path()

    @_cached
    def tref():
        from models import gpt2

        return gpt2.torch_reference()

    def inputs(case):
        from models import gpt2

        t = int(case.split("=")[1])
        return [np.random.default_rng(0).integers(0, gpt2.VOCAB, t).astype(np.int64)]

    def build(device):
        from models import gpt2

        return gpt2.build(gpt2.weights(tref()), device=device, last_only=True)

    def torch(device):
        import torch as T

        m = tref().to(device)
        return lambda case: (lambda x=T.from_numpy(inputs(case)[0])[None].to(device): m(x, logits_to_keep=1))

    return Target("gpt2", "GPT-2 124M", ["prefill T=128", "prefill T=512"], "prefill T=128", inputs, build, torch)


def _gpt2_decode() -> Target:
    """GPT-2 one decode step (build_decode) at position P with a persistent KV cache, as bench_m6_models.py's
    "decode P=512" case. The cache contents do not change the work (rows 0..P are attended either way), so the
    profile does not prefill it first."""
    _repo_on_path()

    def inputs(case):
        p = int(case.split("=")[1])
        return [np.array([464], np.int64), np.array([p], np.int64)]

    def build(device):
        from models import gpt2

        return gpt2.build_decode(gpt2.weights(_gpt2_ref()), device=device)

    return Target("gpt2_decode", "GPT-2 124M", ["decode P=512"], "decode P=512", inputs, build, None)


@_cached
def _gpt2_ref():
    _repo_on_path()
    from models import gpt2

    return gpt2.torch_reference()


# ------------------------------------------------------------------------------------------------------ Qwen3-ASR

def _qwen3asr(part: str) -> Target:
    """Qwen3-ASR-1.7B optimized ("fused") graphs, bench_qwen3asr.py's cases on the golden inputs (Q1 data).
    enc: the encoder on a clip. prefill: one <= 2048-id chunk at pos 0 (the clip's whole prompt when T <= 2048).
    decode: one step attending over C keys; the cache is not prefilled (the work does not depend on its contents).
    The KV cache is the caller's mutable input, allocated on the build's device (build runs before inputs)."""
    _repo_on_path()
    box = {}

    def build(device):
        from models.qwen3_asr import model as M

        box["device"] = device
        sd = M.load_weights_opt()
        opts = M.runtime_options(f"{HOST}-{device}")
        return (M.build_encoder if part == "enc" else M.build_generate)(sd, device, variant="opt", options=opts)

    def clip(case):
        from models.qwen3_asr import reference as R

        return R.load_ref("s" + case.split()[1].rstrip("s"))

    def inputs(case):
        from models.qwen3_asr import model as M

        if part == "enc":
            r = clip(case)
            return [np.ascontiguousarray(r["inputs/features"]), np.ascontiguousarray(r["inputs/n_audio"])]
        if part == "prefill":
            r = clip(case)
            ids, n_audio = r["inputs/ids"][:2048], int(r["inputs/n_audio"][0])
            k1 = min(max(len(ids) - M.AUDIO_START, 0), n_audio)
            audio = (np.random.default_rng(0).standard_normal((k1, M.LM_D)) * 0.02).astype(np.float16)
            return [np.ascontiguousarray(ids), audio, np.array([0], np.int64), M.kv_cache(len(ids), box["device"])]
        c = int(case.split("=")[1])
        # The cache as a real caller has it (2026-11-14, I4.50): capacity rounded up to 1024 positions (the benches'
        # rule) and the first c rows filled with non-zero data. An all-zero cache made iPhone decode attention look
        # cheaper than over a prefilled one (bench decode 30 s 34-35.7 ms vs this profile's 32.9 ms at the same C).
        cap = -(-c // 1024) * 1024
        kv = M.kv_cache(cap, box["device"])
        a = kv if isinstance(kv, np.ndarray) else kv.numpy()
        block = (np.random.default_rng(0).standard_normal((c, M.LM_KVH * M.LM_HD), dtype=np.float32) * 0.5).astype(np.float16)
        a[:, :, :c] = block
        return [np.array([11], np.int64), np.zeros((1, M.LM_D), np.float16), np.array([c - 1], np.int64), kv]

    cases = {"enc": ["enc 10s", "enc 30s", "enc 300s"], "prefill": ["prefill 10s", "prefill 30s", "prefill 300s"],
             "decode": ["decode C=170", "decode C=480", "decode C=4096", "decode C=15600"]}[part]
    return Target(f"qwen3asr_{part}", "Qwen3-ASR-1.7B", cases, cases[1], inputs, build, None)


def _llama3(size: str, part: str) -> Target:
    """Llama 3 f16 optimized graph (models/llama3, bench_llama3.py's cases: perfdb DEFAULT_META). prefill T: T real
    text ids at position 0 into a fresh cache. decode C=n: one step at position n; the cache's first n rows filled
    with non-zero data (not prefilled: the work does not depend on its contents).
    part "decode_tio": the token-in / token-out decode step (build_generate(token_io=True)): the graph the recorded
    benchmarks time (bench_llama3*.py --token-io); "decode" is the logits graph (a different GPU load: profile and
    A/B on the _tio targets when comparing with the dashboard numbers)."""
    _repo_on_path()
    box = {}
    tio = part == "decode_tio"

    def build(device):
        from models.llama3 import model as M

        box["device"] = device
        sd = (M.load_weights_mx(size) if size in M.MX  # the MX ports: the fold
              else M.load_weights_gguf(size) if size in M.GGUF  # the GGUF ports: the fold
              else M.load_weights_q8_opt(size) if size in M.Q8 else M.load_weights(size))  # 8-bit: the folded checkpoint
        return M.build_generate(sd, size, device, "opt", options=M.runtime_options(f"{HOST}-{device}"), token_io=tio)

    def inputs(case):
        import sys as _sys
        from pathlib import Path as _P

        from models.llama3 import model as M

        _sys.path.insert(0, str(_P(M.__file__).resolve().parents[2] / "bench" / "models"))
        from bench_llama3_baselines import _ids

        kind, arg = case.split(" ")

        def filled(cap, c):  # a cache of cap rows, the first c filled with non-zero data
            kv = M.kv_cache(size, cap, box["device"])
            a = kv if isinstance(kv, np.ndarray) else kv.numpy()
            rng = np.random.default_rng(0)  # per layer and K / V in float32: a big model's cache is GBs (no f64 copy)
            for li in range(a.shape[0]):
                for j in range(a.shape[1]):
                    a[li, j, :c] = (rng.standard_normal(a[li, j, :c].shape, dtype=np.float32) * 0.5).astype(np.float16)
            return kv

        if kind == "prefill":
            # "prefill T" (position 0) or "prefill T@P" (a T-id chunk at position P over P filled rows: the E2E
            # scenarios' later chunks, e.g. 48@1199 / 2048@4096; 2026-12-10)
            t, p = (int(x) for x in arg.split("@")) if "@" in arg else (int(arg), 0)
            kv = filled(p + t, p) if p else M.kv_cache(size, t, box["device"])
            return [np.ascontiguousarray(_ids(t)), np.array([p], np.int64), kv]
        c = int(arg.split("=")[1])
        return [np.array([1234], np.int64), np.array([c], np.int64), filled(c + 1, c)]

    big = size in ("8b", "8b-q8", "8b-q4", "8b-q8_0", "8b-q4_k_m")
    cases = {"prefill": ["prefill 16", "prefill 128", "prefill 512", "prefill 2048"],
             "decode": ["decode C=128", "decode C=1024", "decode C=4096", "decode C=16384" if big else "decode C=8192"]}[
        "decode" if tio else part]
    title = {"8b": "Llama-3.1-8B-Instruct", "1b": "Llama-3.2-1B-Instruct", "8b-q8": "Llama-3.1-8B-Instruct-8bit",
             "3b-q8": "Llama-3.2-3B-Instruct-8bit", "8b-q4": "Llama-3.1-8B-Instruct-4bit",
             "3b-q4": "Llama-3.2-3B-Instruct-4bit", "8b-q8_0": "Llama-3.1-8B-Instruct-Q8_0",
             "3b-q8_0": "Llama-3.2-3B-Instruct-Q8_0", "8b-q4_k_m": "Llama-3.1-8B-Instruct-Q4_K_M",
             "3b-q4_k_m": "Llama-3.2-3B-Instruct-Q4_K_M", "3b-mxfp8": "Llama-3.2-3B-Instruct-MXFP8",
             "3b-mxfp4": "Llama-3.2-3B-Instruct-MXFP4"}[size]
    return Target(f"llama3_{size.replace('-', '_')}_{part}", title, cases, cases[0], inputs, build, None)


REGISTRY: dict[str, Callable[[], Target]] = {
    "kokoro": _kokoro,
    "mnist": _mnist,
    "resnet18": lambda: _vision("resnet18"),
    "mobilenet_v2": lambda: _vision("mobilenet_v2"),
    "dcgan_g": lambda: _dcgan("g"),
    "dcgan_d": lambda: _dcgan("d"),
    "gpt2": _gpt2,
    "gpt2_decode": _gpt2_decode,
    "qwen3asr_enc": lambda: _qwen3asr("enc"),
    "qwen3asr_prefill": lambda: _qwen3asr("prefill"),
    "qwen3asr_decode": lambda: _qwen3asr("decode"),
    "llama3_8b_prefill": lambda: _llama3("8b", "prefill"),
    "llama3_8b_decode": lambda: _llama3("8b", "decode"),
    "llama3_1b_prefill": lambda: _llama3("1b", "prefill"),
    "llama3_1b_decode": lambda: _llama3("1b", "decode"),
    "llama3_1b_decode_tio": lambda: _llama3("1b", "decode_tio"),  # the recorded decode graph (megakernel baseline)
    "llama3_8b_q8_prefill": lambda: _llama3("8b-q8", "prefill"),
    "llama3_8b_q8_decode": lambda: _llama3("8b-q8", "decode"),
    "llama3_3b_q8_prefill": lambda: _llama3("3b-q8", "prefill"),
    "llama3_3b_q8_decode": lambda: _llama3("3b-q8", "decode"),
    "llama3_8b_q4_prefill": lambda: _llama3("8b-q4", "prefill"),
    "llama3_8b_q4_decode": lambda: _llama3("8b-q4", "decode"),
    "llama3_3b_q4_prefill": lambda: _llama3("3b-q4", "prefill"),
    "llama3_3b_q4_decode": lambda: _llama3("3b-q4", "decode"),
    # token-in / token-out decode steps: the graphs the recorded decode numbers time (bench --token-io)
    "llama3_8b_q8_decode_tio": lambda: _llama3("8b-q8", "decode_tio"),
    "llama3_3b_q8_decode_tio": lambda: _llama3("3b-q8", "decode_tio"),
    "llama3_8b_q4_decode_tio": lambda: _llama3("8b-q4", "decode_tio"),
    "llama3_3b_q4_decode_tio": lambda: _llama3("3b-q4", "decode_tio"),
    "llama3_8b_q8_0_prefill": lambda: _llama3("8b-q8_0", "prefill"),
    "llama3_8b_q8_0_decode": lambda: _llama3("8b-q8_0", "decode"),
    "llama3_8b_q8_0_decode_tio": lambda: _llama3("8b-q8_0", "decode_tio"),
    "llama3_3b_q8_0_prefill": lambda: _llama3("3b-q8_0", "prefill"),
    "llama3_3b_q8_0_decode": lambda: _llama3("3b-q8_0", "decode"),
    "llama3_3b_q8_0_decode_tio": lambda: _llama3("3b-q8_0", "decode_tio"),
    "llama3_8b_q4_k_m_prefill": lambda: _llama3("8b-q4_k_m", "prefill"),
    "llama3_8b_q4_k_m_decode_tio": lambda: _llama3("8b-q4_k_m", "decode_tio"),
    "llama3_3b_q4_k_m_prefill": lambda: _llama3("3b-q4_k_m", "prefill"),
    "llama3_3b_q4_k_m_decode_tio": lambda: _llama3("3b-q4_k_m", "decode_tio"),
    "llama3_3b_mxfp8_prefill": lambda: _llama3("3b-mxfp8", "prefill"),
    "llama3_3b_mxfp8_decode_tio": lambda: _llama3("3b-mxfp8", "decode_tio"),
    "llama3_3b_mxfp4_prefill": lambda: _llama3("3b-mxfp4", "prefill"),
    "llama3_3b_mxfp4_decode_tio": lambda: _llama3("3b-mxfp4", "decode_tio"),
}


def lkm_target(path: str, inputs_npz: str | None) -> Target:
    """A saved .lkm: inputs from an .npz (arrays in argument order: arr_0, arr_1, ... or sorted keys). Keys starting
    with "_" are metadata, not arguments: "_mutable" = indices of the mutable inputs (lk.MutableType, e.g. KV caches;
    a loaded .lkm does not keep its input types, and the phone takes mutable inputs only as device tensors)."""
    def inputs(case):
        if not inputs_npz:
            raise SystemExit("an .lkm target needs --inputs file.npz (its arguments, in order)")
        with np.load(inputs_npz) as z:
            keys = sorted((k for k in z.files if not k.startswith("_")), key=lambda k: (len(k), k))
            return [z[k][()] if z[k].ndim == 0 else z[k] for k in keys]

    def build(device):
        import lokinfer as lk

        m = lk.load(path)
        if inputs_npz:
            with np.load(inputs_npz) as z:
                mut = {int(i) for i in z["_mutable"]} if "_mutable" in z.files else set()
            if mut:
                args = inputs(None)
                m.input_types = [lk.MutableType(lk.f16 if a.dtype == np.float16 else lk.f32, list(a.shape)) if i in mut
                                 else None for i, a in enumerate(args)]
        return m

    return Target(path, Path(path).stem, ["inputs"], "inputs", inputs, build, None, {"lkm": True})


def kernel_case_target(name: str) -> Target:
    """One optimized f16 GPU op from bench/kernels/bench_f16_fused_gpu.py's case list ("kcase:<case name>"), repeated 8x
    per call: for per-kernel GPU counters (`prof-lokinfer counters`) and kernel-level profiles. Note: the repeats reuse
    the same weights, which then come from the 48 MB SLC (decode GEMV counters are optimistic, as in the kernel bench)."""
    import importlib.util

    case = name.split(":", 1)[1]
    path = ROOT / "bench" / "kernels" / "bench_f16_fused_gpu.py"
    spec = importlib.util.spec_from_file_location("bench_f16_fused_gpu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    known = {c[0]: c for c in mod.cases(False)}
    if case not in known:
        raise SystemExit(f"unknown kernel case '{case}' (known: {', '.join(known)})")
    _, specs, opt, _basic = known[case]

    def build(device):
        if device != "gpu":
            raise SystemExit("kernel cases are GPU ops")
        mod.DEV = "gpu"
        return mod.build(opt, specs, reps=8)

    return Target(name, f"kernel {case}", [case], case, lambda c: mod.mac_inputs(specs), build, None)


def target_for(name: str, inputs_npz: str | None = None) -> Target:
    if name.endswith(".lkm"):
        return lkm_target(name, inputs_npz)
    if name.startswith("kcase:"):
        return kernel_case_target(name)
    if name not in REGISTRY:
        raise SystemExit(f"unknown model '{name}' (known: {', '.join(REGISTRY)}, or a .lkm path)")
    return REGISTRY[name]()
