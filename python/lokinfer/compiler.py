"""Tracing compiler front: `compile(fn, inputs=...)` -> CompiledModel."""
from __future__ import annotations

import numpy as np

from . import _lokinfer as _C
from .dims import Sym
from .dtypes import f32, i64
from .graph import Graph, Value, tracing
from .tensor import Tensor, from_numpy
from .types import ScalarType, TensorType


def _input_type(x, idx: int, dynamic: bool):
    if isinstance(x, (TensorType, ScalarType)):
        return x
    if isinstance(x, np.ndarray):
        x = from_numpy(x)
    if isinstance(x, Tensor):
        shape = [Sym(f"D{idx}_{j}") for j in range(x.ndim)] if dynamic else list(x.shape)
        return TensorType(x.dtype, shape)
    if isinstance(x, bool):
        raise TypeError("bool scalar inputs are not supported yet")
    if isinstance(x, float):
        return ScalarType(f32)
    if isinstance(x, int):
        return ScalarType(i64)
    raise TypeError(f"unsupported input {type(x).__name__}")


def _native_input(a):
    if isinstance(a, np.ndarray):
        a = from_numpy(np.ascontiguousarray(a))
    elif hasattr(a, "__dlpack__") and not isinstance(a, Tensor):
        from .tensor import from_torch

        a = from_torch(a)
    return a._t if isinstance(a, Tensor) else a


def _native_mutable(a, idx: int):
    """A mutable input (lk.MutableType): written in place, so it must be bound with no copy and no conversion."""
    where = f"input {idx} is mutable (written in place)"
    if isinstance(a, Tensor):
        return a._t
    if isinstance(a, np.ndarray):
        if not a.flags.c_contiguous or not a.flags.writeable:
            raise ValueError(f"{where}: numpy arrays must be C-contiguous and writeable (a copy would lose the writes)")
        return from_numpy(a)._t
    if hasattr(a, "__dlpack__"):
        from .tensor import from_torch

        if hasattr(a, "is_contiguous") and not a.is_contiguous():
            raise ValueError(f"{where}: torch tensors must be contiguous")
        return from_torch(a)._t
    raise TypeError(f"{where}: needs an array / tensor, got {type(a).__name__}")


def _native_output(o):
    """A caller-provided output: lokinfer Tensor, contiguous numpy array or torch tensor (CPU or MPS), never copied."""
    if o is None:
        return None
    if isinstance(o, Tensor):
        return o._t
    if isinstance(o, np.ndarray):
        if not o.flags.c_contiguous or not o.flags.writeable:
            raise ValueError("out= numpy arrays must be C-contiguous and writeable")
        return from_numpy(o)._t
    if hasattr(o, "__dlpack__"):
        from .tensor import from_torch

        if hasattr(o, "is_contiguous") and not o.is_contiguous():
            raise ValueError("out= torch tensors must be contiguous")
        return from_torch(o)._t
    raise TypeError(f"unsupported out= value {type(o).__name__}")


class Pending:
    """Handle of an asynchronous call (`CompiledModel.submit`). `wait()` returns what the call returns (or raises
    its error); `done()` tells whether it finished."""

    __slots__ = ("_future",)

    def __init__(self, future):
        self._future = future

    def done(self) -> bool:
        return self._future.done()

    def wait(self, timeout: float | None = None):
        return self._future.result(timeout)


class CompiledModel:
    def __init__(self, exe, model, text: str, input_types: list, single: bool, externals=(), options=None):
        self._exe = exe
        self._options = dict(options or {})  # runtime settings (docs/runtime.md "Runtime options")
        self._model = model
        self._externals = list(externals)  # (name, native tensor) for save()
        self.source_ir = text
        self.input_types = input_types
        self._single = single
        self._worker = None  # one thread per model for submit(): calls of a model run one at a time, in order
        self._entry_meta: dict = {}  # multi-entry models (compile_multi): name -> (input_types, single)
        self._parent = None  # an entry point's main model (shares its worker; save / bake / options go through it)

    @property
    def uses_gpu(self) -> bool:
        return self._exe.uses_gpu

    @property
    def entry_names(self) -> list[str]:
        """Extra entry points of a multi-entry model (compile_multi), in order; [] otherwise."""
        return list(self._exe.entry_names) if self._parent is None else []

    def entry(self, name: str) -> "CompiledModel":
        """An extra entry point of a multi-entry model (compile_multi): callable like the model, sharing its init
        results (weights captured once, transformed once), constants and memory pools. Entries of one model never
        run concurrently: their submit() goes through the main model's worker. Get entries again after
        set_options / bake_init / internalize (those re-create the executable)."""
        if self._parent is not None:
            return self._parent.entry(name)
        exe = self._exe.entry(name)
        if exe is None:
            raise KeyError(f"no entry point {name!r} (have: {self.entry_names})")
        types, single = self._entry_meta.get(name, ([], exe.num_outputs == 1))  # loaded .lkm: from the IR
        e = CompiledModel(exe, self._model, self.source_ir, types, single, options=self._options)
        e._parent = self
        e._entry_name = name  # remote executors run it as ENTRY(model id of the main model, name)
        return e

    def _main(self) -> "CompiledModel":
        return self._parent if self._parent is not None else self

    def ir_text(self) -> str:
        """IR after the compiler pipeline."""
        return self._model.ir_text()

    def save(self, path: str, *, bake_init: bool = False, runtime_options=None) -> None:
        """Writes a self-contained .lkm (captured weights are internalized). bake_init=True stores init's results
        (e.g. transposed weights) instead of their inputs, so loading does no init work (see bake_init()).
        runtime_options: the model's tuned settings per device ({"mac-gpu": {key: value}, ...}, the format of
        models/<m>/runtime_options.json, or that file's path), stored in the file; the C++ runtime applies the entry
        of the device it runs on for every key its caller did not set (docs/runtime.md)."""
        self._whole_model("save")
        self._drain()
        model = _C.bake_init(self._model, self._externals)[0] if bake_init else self._model
        _C.save_model(model, str(path), self._externals, runtime_options_metadata(runtime_options))

    def metadata(self) -> dict:
        """The model file's string metadata (e.g. "runtime_options.<device>.<key>")."""
        return dict(_C.model_metadata(self._model))

    def bake_init(self) -> dict:
        """Runs init once and replaces its computed results (weights transformed by hoisted kernels) with constants;
        init work nothing else needs is removed, and the executable is re-created. Safe: arenas, persistent state
        and models whose init defines symbols are left alone. Returns statistics
        (baked, baked_bytes, init_ops_before, init_ops_after)."""
        self._whole_model("bake_init")
        self._drain()
        model, stats = _C.bake_init(self._model, self._externals)
        self._exe = _C.create_executable(model, self._externals, self._options)
        self._model = model
        return dict(stats)

    def internalize(self) -> "CompiledModel":
        """Copies the captured tensors (external constants) into the model: later writes to those tensors no longer
        affect it, and they may be freed. Re-creates the executable (init runs again). Returns self."""
        self._whole_model("internalize")
        self._drain()
        if self._externals:
            model = _C.internalize_model(self._model, self._externals)
            self._exe = _C.create_executable(model, [], self._options)
            self._model = model
            self._externals = []
        return self

    @property
    def options(self) -> dict:
        """The runtime settings this model's executable was created with (a copy)."""
        return dict(self._options)

    def set_options(self, options: dict | None) -> "CompiledModel":
        """Re-creates the executable with these runtime settings (init runs again; weights are not copied). For A/B
        runs of runtime / kernel variants in one process. Returns self."""
        self._whole_model("set_options")
        self._drain()
        opts = {str(k): str(v) for k, v in (options or {}).items()}
        self._exe = _C.create_executable(self._model, self._externals, opts)
        self._options = opts
        return self

    def _whole_model(self, what: str) -> None:
        if self._parent is not None:
            raise RuntimeError(f"{what}() applies to the whole model: call it on the main model, not an entry point")

    @property
    def num_external_constants(self) -> int:
        return len(self._externals)

    def _call(self, args, out):
        from .types import BufferType

        native = [_native_mutable(a, i) if i < len(self.input_types) and isinstance(self.input_types[i], BufferType)
                  else _native_input(a) for i, a in enumerate(args)]
        outs = None
        if out is not None:
            given = [out] if self._single and not isinstance(out, (list, tuple)) else list(out)
            outs = [_native_output(o) for o in given]
        results = [Tensor(t) for t in self._exe.run(native, outs)]
        if outs is not None:  # hand back the caller's own objects for the outputs it provided
            results = [g if g is not None else r for g, r in zip(given, results)]
        return results[0] if self._single else tuple(results)

    def __call__(self, *args, out=None):
        """Runs the model synchronously. out=: the output(s) to write into (one per output, None = allocate);
        lokinfer Tensors, contiguous numpy arrays or torch tensors (CPU or MPS), filled without a copy when the output
        is computed by the model (docs/python-api.md)."""
        if self._main()._worker is not None:
            return self.submit(*args, out=out).wait()  # keep the order with pending submits
        return self._call(args, out)

    def submit(self, *args, out=None) -> Pending:
        """Starts the call on the model's worker thread and returns at once; `.wait()` gives the result. The native
        call releases the GIL, so Python keeps running meanwhile. Calls of one model run one at a time, in submit
        order; the arguments must not be written until the call is done."""
        m = self._main()  # entry points share the main model's worker: one call at a time per model
        if m._worker is None:
            from concurrent.futures import ThreadPoolExecutor

            m._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lokinfer-model")
        return Pending(m._worker.submit(self._call, args, out))

    def _drain(self):
        w = self._main()._worker
        if w is not None:
            w.submit(lambda: None).result()

    def __del__(self):
        w = getattr(self, "_worker", None)
        if w is not None:
            w.shutdown(wait=True)


def compile(fn, inputs=None, *, dynamic: bool = False, input_types=None, pipeline=None,
            options: dict | None = None) -> CompiledModel:
    """Traces `fn` with symbolic values and compiles it.

    inputs:      example Tensors/arrays/scalars (static shapes unless dynamic=True)
    dynamic:     every input dim becomes its own symbol
    input_types: explicit TensorType/ScalarType list (parametric shapes, e.g. [N, N])
    pipeline:    override the pass list (default: the full pipeline)
    options:     runtime settings {"gpu.early_commit": 4, ...} (lokinfer.runtime_settings(); docs/runtime.md)
    """
    if input_types is None:
        if inputs is None:
            raise ValueError("give inputs or input_types")
        input_types = [_input_type(x, i, dynamic) for i, x in enumerate(inputs)]
    g = Graph()
    args = [g.add_arg(t, hint=f"in{i}_") for i, t in enumerate(input_types)]
    with tracing(g):
        out = fn(*args)
    single = isinstance(out, Value)
    outs = [out] if single else list(out)
    for o in outs:
        if not isinstance(o, Value):
            raise TypeError("the traced function must return traced values")
    text = g.to_text(outs)
    passes = list(pipeline) if pipeline is not None else _C.default_pipeline()
    model = _C.compile_text(text, passes, [])
    opts = {str(k): str(v) for k, v in (options or {}).items()}
    exe = _C.create_executable(model, g.externals, opts)
    return CompiledModel(exe, model, text, input_types, single, g.externals, opts)


def _trace(g: Graph, fn, input_types):
    args = [g.add_arg(t, hint=f"in{i}_") for i, t in enumerate(input_types)]
    with tracing(g):
        out = fn(*args)
    single = isinstance(out, Value)
    outs = [out] if single else list(out)
    for o in outs:
        if not isinstance(o, Value):
            raise TypeError("the traced function must return traced values")
    return outs, single


def compile_multi(entries: dict, *, pipeline=None, options: dict | None = None) -> CompiledModel:
    """One model with several entry points (docs/compiler.md "Multiple entry points"), e.g. prefill + decode over
    the same weights: {name: (fn, input_types)}, in order. The first is the main entry (the returned model); the
    others are `model.entry(name)`. Tensors captured by several entries are bound once, and init work over them
    (weight transforms hoisted by the compiler) runs once and is shared."""
    if not entries:
        raise ValueError("compile_multi needs at least one entry")
    shared = {"names": {}, "list": []}
    regions, meta = [], {}
    for i, (name, spec) in enumerate(entries.items()):
        fn, input_types = spec
        g = Graph(shared)
        outs, single = _trace(g, fn, list(input_types))
        if i and not str(name).isidentifier():
            raise ValueError(f"entry name {name!r} must be an identifier")
        regions.append(g.region_text(outs, None if i == 0 else str(name)))
        meta[str(name)] = (list(input_types), single)
    text = "model {\n  init {\n    return\n  }\n" + "".join(regions) + "}\n"
    passes = list(pipeline) if pipeline is not None else _C.default_pipeline()
    model = _C.compile_text(text, passes, [])
    opts = {str(k): str(v) for k, v in (options or {}).items()}
    exe = _C.create_executable(model, shared["list"], opts)
    first = next(iter(meta.values()))
    m = CompiledModel(exe, model, text, first[0], first[1], shared["list"], opts)
    m._entry_meta = {k: v for k, v in list(meta.items())[1:]}
    return m


def load(path: str, *, options: dict | None = None) -> CompiledModel:
    """Loads a .lkm written by CompiledModel.save (mmapped, zero-copy weights)."""
    model = _C.load_model(str(path))
    opts = {str(k): str(v) for k, v in (options or {}).items()}
    exe = _C.create_executable(model, [], opts)
    return CompiledModel(exe, model, model.ir_text(), [], model.num_outputs == 1, options=opts)


def load_split(skeleton: str, constants: list, *, options: dict | None = None) -> CompiledModel:
    """Loads one graph of a model folder: its .lkm skeleton + one file per constant (as lkm_split wrote them)."""
    model = _C.load_model_split(str(skeleton), [str(c) for c in constants])
    opts = {str(k): str(v) for k, v in (options or {}).items()}
    exe = _C.create_executable(model, [], opts)
    return CompiledModel(exe, model, model.ir_text(), [], model.num_outputs == 1, options=opts)


def compile_ir(text: str, *, externals: dict | None = None, internals: dict | None = None, pipeline=None,
               single: bool = True) -> CompiledModel:
    """Compiles textual IR directly (const.external / const.internal data by name)."""
    ext = [(k, (v if isinstance(v, Tensor) else from_numpy(np.ascontiguousarray(v)))._t) for k, v in (externals or {}).items()]
    inte = [(k, (v if isinstance(v, Tensor) else from_numpy(np.ascontiguousarray(v), copy=True))._t)
            for k, v in (internals or {}).items()]
    passes = list(pipeline) if pipeline is not None else _C.default_pipeline()
    model = _C.compile_text(text, passes, inte)
    exe = _C.create_executable(model, ext)
    return CompiledModel(exe, model, text, [], single, ext)


def runtime_settings() -> list[dict]:
    """The known runtime settings: key, overriding environment variable, scope ("model" / "process"), meaning."""
    return [{"key": k, "env": e, "scope": sc, "help": h} for k, e, sc, h in _C.runtime_settings()]


def runtime_options_metadata(runtime_options) -> list:
    """{"<device>": {key: value}} (or a runtime_options.json path) -> [("runtime_options.<device>.<key>", value)];
    "_"-prefixed keys are comments and dropped."""
    import json
    from pathlib import Path

    if runtime_options is None:
        return []
    if isinstance(runtime_options, (str, Path)):
        runtime_options = json.loads(Path(runtime_options).read_text())
    known = {k for k, *_ in _C.runtime_settings()}
    out = []
    for dev, kv in runtime_options.items():
        if dev.startswith("_"):
            continue
        for k, v in (kv or {}).items():
            if k.startswith("_") or k.startswith("model."):  # comments; model-level settings (read by the model code)
                continue
            if k not in known:
                raise ValueError(f"runtime_options[{dev}]: unknown setting {k!r}")
            out.append((f"runtime_options.{dev}.{k}", str(v)))
    return out


def runtime_options(model: str, device: str, path=None) -> dict:
    """A model's tuned runtime settings for one device ("mac-gpu", "iphone-gpu", ...), from
    models/<model>/runtime_options.json ({"<device>": {key: value}}, keys starting with "_" are comments, keys
    starting with "model." are model-level settings the model's graph builder reads and strips, e.g. Llama 3's
    model.q80_cert_head);
    {} when the file or the device is missing (the built-in defaults)."""
    import json
    from pathlib import Path

    p = Path(path) if path else Path(__file__).resolve().parents[2] / "models" / model / "runtime_options.json"
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return {k: str(v) for k, v in (data.get(device) or {}).items() if not k.startswith("_")}
