"""Y-int32 by P. C. O'Brien. Implemented and researched with Gemini."""
from .core import (
    Yint32,
    RADIX,
    HALF,
    DEFAULT_SCALE,
    code_limits,
    split,
    join,
    certified_argmax,
    argmax,
    fit_scale,
)
from .bitboard import Yint32Mask, pack_bgf_masks, certify_disjoint, exact_and

__version__ = "0.1.0"
quantize = Yint32.quantize
encode = Yint32.encode
from_int32 = Yint32.from_int32
from_int64 = Yint32.from_int64
upgrade_int32 = Yint32.upgrade_int32

__all__ = [
    "Yint32",
    "Yint32Mask",
    "RADIX",
    "HALF",
    "DEFAULT_SCALE",
    "code_limits",
    "split",
    "join",
    "certified_argmax",
    "argmax",
    "fit_scale",
    "quantize",
    "encode",
    "from_int32",
    "from_int64",
    "upgrade_int32",
    "pack_bgf_masks",
    "certify_disjoint",
    "exact_and",
]
