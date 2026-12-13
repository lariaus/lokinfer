"""Experimental persistent decode megakernels (docs/megakernels/). Their kernels exist only in builds configured with
-DLOKINFER_BUILD_MEGAKERNELS=ON (Python module + LokiHost); `available()` says whether this one has them."""
from ..dtypes import i64
from ..ops._def import check, kernel_op
from ..types import TensorType


def available() -> bool:
    """Whether the loaded runtime was built with the megakernels (their kernels are registered)."""
    from .. import _lokinfer as _C
    return "mk_smoke_gpu" in _C.registered_kernels()


@kernel_op("mk_smoke_gpu")
def mk_smoke_gpu(x):
    """K1 smoke megakernel: one persistent grid of G threadgroups through 64 x 2 grid barriers (megakernels/smoke/).
    x i64[N] (reads x[0]; N >= 1, so outputs chain) -> i64[4]: [x[0] + 64 * G (G + 1) / 2, G, slot-sum mismatches,
    barrier timeouts]."""
    check(isinstance(x.type, TensorType) and x.dtype is i64 and x.rank == 1, "x must be i64[N]")
    return TensorType(i64, [4])
