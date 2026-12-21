"""mlx_lm.server with Gemma 4 MoE routers in mlx-lm's own convention (run with the baselines' mlx-lm venv python):

    python bench/server/mlx_server_launch.py --model <mlx folder> --port N ...   (mlx_lm.server's own arguments)

The Q4_0 MLX folder keeps the checkpoint's f32 routers, which promote MLX's whole residual stream to f32 (decode
41 vs 14.8 ms on the 26B); mlx-lm's own conversions ship f16 routers with an 8-bit router.proj (its gemma4
quant_predicate). This applies that convention after load, as the E2E runner's MLX worker does
(bench/e2e/workers/mlx_worker.py _mlx_lm_router): mlx_lm.server at its best. Other models load unchanged."""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import server


def _mlx_lm_router(model):
    lm = getattr(model, "language_model", model)
    routers = [l.router for l in lm.model.layers if getattr(l, "router", None) is not None]
    for r in routers:
        r.proj.weight = r.proj.weight.astype(mx.float16)
        r.scale, r.per_expert_scale = r.scale.astype(mx.float16), r.per_expert_scale.astype(mx.float16)
    if routers:
        nn.quantize(model, group_size=64, bits=8, class_predicate=lambda p, m: p.endswith("router.proj"))


_load = server.load


def _load_router(*args, **kwargs):
    out = _load(*args, **kwargs)
    _mlx_lm_router(out[0])
    return out


server.load = _load_router

if __name__ == "__main__":
    server.main()
