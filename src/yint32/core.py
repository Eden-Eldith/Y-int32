"""P. C. O'Brien's Y-int32, extending Y-int8 and Y-int16 to signed 32-bit planes.

Two signed 32-bit integer planes (A, B) represent exact 64-bit fixed-point codes:
    q = 2^32 * A + B + bias,   A, B in [-2^31, 2^31 - 1],   bias in {0, 2^31}.

- Y0 (bias = 0):       q in [-2^63 - 2^31, 2^63 - 2^31 - 1] (residual centred on coarse A)
- YC (bias = 2^31):    q in [-2^63, 2^63 - 1]               (every exact signed INT64 code)

At the default scale 2^62, Y-int32 provides 62 fractional bits (9 bits beyond
IEEE-754 float64's 53-bit significand) in the same 8-byte footprint as INT64.
"""
from __future__ import annotations

import decimal
import math
import numbers
import numpy as np

RADIX = 1 << 32
HALF = 1 << 31
DEFAULT_SCALE = 1 << 62
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def code_limits(bias: int = 0) -> tuple[int, int]:
    if isinstance(bias, bool) or not isinstance(bias, numbers.Integral) or int(bias) not in (0, HALF):
        raise ValueError("bias must be 0 or 2147483648 (2^31)")
    b = int(bias)
    return -(1 << 63) - HALF + b, (1 << 63) - HALF - 1 + b


def _scale(s: float) -> float:
    if isinstance(s, bool) or not isinstance(s, numbers.Real) or not math.isfinite(float(s)) or float(s) <= 0:
        raise ValueError("scale must be positive and finite")
    return float(s)


def _integer(q) -> np.ndarray:
    arr = np.asarray(q)
    if arr.dtype == object:
        if arr.size and not all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in arr.flat):
            raise TypeError("integer values required")
        return arr
    if arr.dtype.kind not in "iu":
        raise TypeError("integer values required")
    return arr


def _to_obj_ints(q: np.ndarray) -> np.ndarray:
    if q.dtype == object:
        return np.vectorize(int, otypes=[object])(q) if q.size else q.copy()
    return q.astype(object)


def split(codes, bias: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split exact integer codes into signed (int32 A, int32 B) planes."""
    lo, hi = code_limits(bias)
    q = _integer(codes)
    b = int(bias)
    if q.size == 0:
        return np.empty(q.shape, dtype=np.int32), np.empty(q.shape, dtype=np.int32)

    if q.dtype == np.int64 and b == HALF:
        # Fast exact bit-manipulation path for full signed int64 (YC).
        # q = 2^32 * A + B + 2^31  <=>  q_u = (A << 32) | (B ^ 0x80000000)
        u = q.view(np.uint64)
        low_u = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        high_u = (u >> np.uint64(32)).astype(np.uint32)
        a_arr = high_u.view(np.int32).copy()
        b_arr = (low_u ^ np.uint32(HALF)).view(np.int32).copy()
        return a_arr, b_arr

    if q.dtype == np.int64 and b == 0:
        qmin, qmax = int(q.min()), int(q.max())
        if qmin < lo or qmax > hi:
            raise OverflowError(f"code outside [{lo}, {hi}]")
        # For Y0 with int64 inputs inside [-2^63, 2^63 - 2^31 - 1]:
        # v + 2^31 fits safely in signed int64!
        v = q + HALF
        a_arr = (v >> 32).astype(np.int32)
        b_arr = (q - a_arr.astype(np.int64) * RADIX).astype(np.int32)
        return a_arr, b_arr

    # Arbitrary-precision exact path (handles Y0's negative tail below -2^63 and uint64/object).
    flat = [int(v) for v in q.flat]
    if min(flat) < lo or max(flat) > hi:
        raise OverflowError(f"code outside [{lo}, {hi}]")
    a_list = []
    b_list = []
    for val in flat:
        v = val - b
        a_i = (v + HALF) // RADIX
        b_i = v - a_i * RADIX
        a_list.append(a_i)
        b_list.append(b_i)
    return (
        np.array(a_list, dtype=np.int32).reshape(q.shape),
        np.array(b_list, dtype=np.int32).reshape(q.shape),
    )


def join(a, b, bias: int = 0, *, exact_object: bool = False) -> np.ndarray:
    """Recombine signed int32 planes into int64 (or object int when Y0 underflows int64)."""
    code_limits(bias)
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.int32 or b.dtype != np.int32 or a.shape != b.shape:
        raise TypeError("equally shaped signed int32 planes required")
    bi = int(bias)
    if exact_object:
        return a.astype(object) * RADIX + b.astype(object) + bi
    if bi == HALF:
        # Exact bijection with signed int64 without overflow.
        high_u = a.view(np.uint32).astype(np.uint64)
        low_u = (b.view(np.uint32) ^ np.uint32(HALF)).astype(np.uint64)
        return ((high_u << np.uint64(32)) | low_u).view(np.int64)
    # Y0: check if any entry falls below I64_MIN (a == -2^31 and b < 0)
    if np.any((a == I32_MIN) & (b < 0)):
        return a.astype(object) * RADIX + b.astype(object)
    return a.astype(np.int64) * RADIX + b.astype(np.int64)


def fit_scale(x, *, bias: int = 0, symmetric: bool = False, axis=None):
    """Fit positive scale placing extrema inside the valid Y-int32 code interval."""
    lo, hi = code_limits(bias)
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite data")
    neg = np.abs(np.min(x, axis=axis, keepdims=axis is not None, initial=0.0))
    pos = np.abs(np.max(x, axis=axis, keepdims=axis is not None, initial=0.0))
    # Leave tiny float64 safety margin (1 - 2^-52) so np.rint never rounds past hi
    hi_safe = float(hi) * (1.0 - 2.0 ** -51)
    lo_safe = float(-lo) * (1.0 - 2.0 ** -51)
    with np.errstate(divide="ignore", over="ignore"):
        s = hi_safe / np.maximum(pos, neg) if symmetric else np.minimum(lo_safe / neg, hi_safe / pos)
    s = np.where((neg == 0) & (pos == 0), float(DEFAULT_SCALE), s)
    s = np.minimum(s, np.finfo(np.float64).max)
    return s if axis is not None else float(s)


def _quantize_exact_decimal(x_arr: np.ndarray, scale: float, lo: int, hi: int) -> np.ndarray:
    """Round float64 * scale to nearest exact integer (ties-to-even) without 53-bit truncation."""
    ctx = decimal.Context(prec=40, rounding=decimal.ROUND_HALF_EVEN)
    d_scale = decimal.Decimal(scale)
    out = np.empty(x_arr.size, dtype=object)
    for idx, val in enumerate(x_arr.flat):
        if not math.isfinite(float(val)):
            raise OverflowError("non-finite value")
        q = int(ctx.multiply(decimal.Decimal(float(val)), d_scale).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
        if q < lo or q > hi:
            raise OverflowError("quantisation would clip")
        out[idx] = q
    return out.reshape(x_arr.shape)


class Yint32:
    """One array, two signed int32 planes. Exact 64-bit codes with 32-bit coarse certification."""

    __slots__ = ("a", "b", "scale", "bias")
    __array_priority__ = 20

    def __init__(self, a, b, scale: float = DEFAULT_SCALE, bias: int = 0):
        code_limits(bias)
        self.a, self.b = np.asarray(a), np.asarray(b)
        if self.a.dtype != np.int32 or self.b.dtype != np.int32 or self.a.shape != self.b.shape:
            raise TypeError("equally shaped signed int32 planes required")
        self.scale, self.bias = _scale(scale), int(bias)

    @classmethod
    def encode(cls, codes, *, scale: float = 1.0, bias: int = 0) -> "Yint32":
        a, b = split(codes, bias)
        return cls(a, b, scale, bias)

    @classmethod
    def quantize(cls, x, *, scale: float = DEFAULT_SCALE, bias: int = 0, exact_decimal: bool = False) -> "Yint32":
        lo, hi = code_limits(bias)
        sc = _scale(scale)
        x_arr = np.asarray(x, np.float64)
        if not np.isfinite(x_arr).all():
            raise OverflowError("quantisation received non-finite values")
        if exact_decimal:
            q_obj = _quantize_exact_decimal(x_arr, sc, lo, hi)
            return cls.encode(q_obj, scale=sc, bias=bias)
        with np.errstate(over="ignore"):
            prod = x_arr * sc
        if not np.isfinite(prod).all():
            raise OverflowError("quantisation would clip")
        # Fast float64 rint path for values safely representable; exact check on bounds.
        if prod.size:
            if float(prod.max()) > float(hi) or float(prod.min()) < float(lo):
                raise OverflowError("quantisation would clip")
        q_f = np.rint(prod)
        # Convert via object for edge values near +/- 2^63 to avoid int64 cast UB
        if q_f.size and (float(q_f.max()) >= float(I64_MAX) or float(q_f.min()) <= float(I64_MIN)):
            q_obj = np.array([int(v) for v in q_f.flat], dtype=object).reshape(q_f.shape)
            return cls.encode(q_obj, scale=sc, bias=bias)
        return cls.encode(q_f.astype(np.int64), scale=sc, bias=bias)

    @classmethod
    def fit(cls, x, *, bias: int = 0, symmetric: bool = False) -> "Yint32":
        return cls.quantize(x, scale=fit_scale(x, bias=bias, symmetric=symmetric), bias=bias)

    @classmethod
    def from_int64(cls, q, *, scale: float = 1.0) -> "Yint32":
        """Exact lossless split of any signed INT64 array into YC (bias = 2^31)."""
        return cls.encode(q, scale=scale, bias=HALF)

    @classmethod
    def from_int32(cls, q, scale32: float = 1 << 30) -> "Yint32":
        """Preserve an existing INT32 coarse plane with zero residual."""
        q = _integer(q)
        if q.size and (int(q.min()) < I32_MIN or int(q.max()) > I32_MAX):
            raise OverflowError("not a signed int32")
        return cls(q.astype(np.int32), np.zeros(q.shape, np.int32), _scale(scale32) * RADIX, bias=0)

    @classmethod
    def upgrade_int32(cls, q, x, scale32: float = 1 << 30) -> "Yint32":
        """Keep an existing INT32 high plane exactly; fill low residual where it fits."""
        coarse = cls.from_int32(q, scale32)
        fine = cls.quantize(x, scale=coarse.scale, bias=0)
        if not np.array_equal(coarse.a, fine.a):
            raise ValueError("nearest fine code needs a different high int32")
        return fine

    def to_int32(self) -> tuple[np.ndarray, float]:
        if not self.bias:
            return self.a.copy(), self.scale / RADIX
        q = self.codes(exact_object=True)
        h = np.array([(int(v) + HALF) // RADIX for v in q.flat], dtype=object).reshape(self.shape)
        if h.size and (max(h.flat) > I32_MAX or min(h.flat) < I32_MIN):
            raise OverflowError("coarse code needs a carry beyond INT32")
        return np.array([int(v) for v in h.flat], dtype=np.int32).reshape(self.shape), self.scale / RADIX

    def to_int64(self) -> np.ndarray:
        q = self.codes(exact_object=True)
        if q.size and (min(q.flat) < I64_MIN or max(q.flat) > I64_MAX):
            raise OverflowError("original code outside INT64")
        return np.array([int(v) for v in q.flat], dtype=np.int64).reshape(self.shape)

    def codes(self, *, exact_object: bool = False) -> np.ndarray:
        return join(self.a, self.b, self.bias, exact_object=exact_object)

    def values(self) -> np.ndarray:
        return (self.a.astype(np.float64) * float(RADIX) + (self.b.astype(np.float64) + float(self.bias))) / self.scale

    def coarse_values(self) -> np.ndarray:
        return (self.a.astype(np.float64) * float(RADIX) + float(self.bias)) / self.scale

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("decoding two planes requires a copy")
        return np.asarray(self.values(), dtype=dtype)

    @property
    def shape(self):
        return self.a.shape

    @property
    def nbytes(self) -> int:
        return self.a.nbytes + self.b.nbytes

    @property
    def T(self) -> "Yint32":
        return Yint32(self.a.T, self.b.T, self.scale, self.bias)

    def __len__(self) -> int:
        return len(self.a)

    def __getitem__(self, i) -> "Yint32":
        return Yint32(self.a[i], self.b[i], self.scale, self.bias)

    def reshape(self, *shape) -> "Yint32":
        return Yint32(self.a.reshape(*shape), self.b.reshape(*shape), self.scale, self.bias)

    def _add(self, other, sign: int) -> "Yint32":
        if not isinstance(other, Yint32):
            return NotImplemented
        if self.scale != other.scale or self.bias != other.bias:
            raise ValueError("matching multiplier and offset required")
        low = self.b.astype(np.int64) + sign * (other.b.astype(np.int64) + self.bias)
        carry = (low + HALF) // RADIX
        high = self.a.astype(np.int64) + sign * other.a.astype(np.int64) + carry
        if np.any(high < I32_MIN) or np.any(high > I32_MAX):
            raise OverflowError("sum outside the code interval")
        return Yint32(high.astype(np.int32), (low - carry * RADIX).astype(np.int32), self.scale, self.bias)

    def __add__(self, other):
        return self._add(other, 1)

    def __sub__(self, other):
        return self._add(other, -1)

    def product_codes(self, other: "Yint32") -> np.ndarray:
        """Exact arbitrary-precision elementwise products of two Y-int32 arrays (128-bit range)."""
        a, c = self.a.astype(object), other.a.astype(object)
        b, d = self.b.astype(object) + self.bias, other.b.astype(object) + other.bias
        return ((a * c) * RADIX + a * d + b * c) * RADIX + b * d

    def dot_exact(self, x) -> np.ndarray:
        """Multiprecision integer numerators (exact 128-bit+ via Python ints)."""
        if self.a.ndim not in (1, 2):
            raise ValueError("use a vector or a matrix of weights")
        q = x.codes(exact_object=True) if isinstance(x, Yint32) else _to_obj_ints(_integer(x))
        if q.ndim not in (1, 2) or q.shape[0] != self.shape[-1]:
            raise ValueError("expected (K,) or (K, batch) inputs")
        return RADIX * (self.a.astype(object) @ q) + (self.b.astype(object) + self.bias) @ q

    def dot_codes(self, x) -> np.ndarray:
        """Exact portable dot product returning object ints (or int64 when provably safe)."""
        if self.a.ndim not in (1, 2):
            raise ValueError("use a vector or a matrix of weights")
        x_arr = _integer(x)
        if x_arr.ndim not in (1, 2) or x_arr.shape[0] != self.shape[-1]:
            raise ValueError("expected (K,) or (K, batch) inputs")
        # For Y-int32 weights (~2^63), dot with any int32 input can exceed int64 (up to ~K * 2^94).
        # Compute high and low planes in int64 when K * peak(x) * 2^31 < 2^63, then combine exactly.
        k = self.shape[-1]
        x_peak = max(abs(int(x_arr.min())), abs(int(x_arr.max()))) if x_arr.size else 0
        if k * x_peak * HALF <= I64_MAX // 2:
            z = x_arr.astype(np.int64, copy=False)
            hi_dot = self.a.astype(np.int64) @ z
            lo_dot = self.b.astype(np.int64) @ z
            out = hi_dot.astype(object) * RADIX + lo_dot.astype(object)
            if self.bias:
                out = out + self.bias * z.sum(axis=0, dtype=np.int64).astype(object)
            return out
        return self.dot_exact(x_arr)

    def __matmul__(self, x):
        return self.dot_exact(x) if isinstance(x, Yint32) else self.dot_codes(x)

    def ge(self, t: int) -> tuple[np.ndarray, int]:
        """Mask in code units and count of residual elements examined."""
        if isinstance(t, bool) or not isinstance(t, numbers.Integral):
            raise TypeError("use an integer code threshold")
        lo, hi = code_limits(self.bias)
        t = int(t)
        if t <= lo or t > hi:
            return np.full(self.shape, t <= lo, dtype=bool), 0
        a_t, b_t = split(t, self.bias)
        a_val, b_val = int(a_t), int(b_t)
        if b_val == -HALF:
            return np.asarray(self.a >= a_val), 0
        tied = self.a == a_val
        out = np.asarray(self.a > a_val)
        out[tied] = self.b[tied] >= b_val
        return out, int(tied.sum())

    def abs_ge(self, t: int) -> tuple[np.ndarray, int]:
        if isinstance(t, bool) or not isinstance(t, numbers.Integral) or t < 1:
            raise ValueError("a positive integer magnitude is required")
        above, r1 = self.ge(int(t))
        right, r2 = self.ge(1 - int(t))
        return above | ~right, r1 + r2

    def argmax(self, x, *, tight: bool = False):
        return argmax(self, x, tight=tight)


def _resolve_col(b: np.ndarray, c: np.ndarray, z: np.ndarray, lim: int) -> int:
    c_max = int(c.max())
    rows = np.flatnonzero(c >= c_max - lim)
    fine = b[rows].astype(np.int64) @ z.astype(np.int64)
    best_r = int(rows[0])
    best_v = int(c[best_r]) * RADIX + int(fine[0])
    for idx in range(1, len(rows)):
        r = int(rows[idx])
        v = int(c[r]) * RADIX + int(fine[idx])
        if v > best_v:
            best_v = v
            best_r = r
    return best_r


def certified_argmax(coarse, x, span=None):
    """Return the coarse leader and boolean proof mask.

    Any column where gap > floor(budget / 2^32) is mathematically certified
    to match the exact 64-bit/128-bit winner without reading plane B.
    """
    c = _integer(coarse)
    if c.ndim not in (1, 2) or not c.shape[0]:
        raise ValueError("nonempty class axis required")
    x_arr = _integer(x)
    if x_arr.ndim != c.ndim or c.shape[1:] != x_arr.shape[1:]:
        raise ValueError("input batch mismatch")
    lead = c.argmax(0)
    if c.shape[0] == 1:
        return lead, np.ones(c.shape[1:], bool)
    abs_x = np.abs(x_arr.astype(object))
    if span is None:
        budget = (RADIX - 1) * abs_x.sum(0)
    else:
        d = _integer(span)
        if d.shape != (x_arr.shape[0],) or np.any(d < 0) or np.any(d > RADIX - 1):
            raise ValueError("invalid residual spans")
        budget = d.astype(object) @ abs_x
    pair = np.partition(c, -2, axis=0)[-2:]
    gap = pair[1].astype(object) - pair[0].astype(object)
    lim = budget // RADIX
    if c.ndim == 1:
        return lead, np.asarray(bool(int(gap) > int(lim)))
    ok = np.array([int(gap[j]) > int(lim[j]) for j in range(c.shape[1])], dtype=bool)
    return lead, ok


def argmax(w: Yint32, x, *, tight: bool = False):
    """Exact certified argmax: read low plane B only for uncertified columns."""
    if w.a.ndim != 2:
        raise ValueError("weights must be a matrix")
    x_arr = _integer(x)
    if x_arr.ndim not in (1, 2) or x_arr.shape[0] != w.shape[1]:
        raise ValueError("expected (K,) or (K, batch) inputs")
    z = x_arr.astype(np.int64, copy=False)
    c = w.a.astype(np.int64) @ z
    span = (w.b.max(0).astype(np.int64) - w.b.min(0).astype(np.int64)) if tight else None
    lead, ok = certified_argmax(c, x_arr, span)
    need = ~ok
    if np.any(need):
        abs_x = np.abs(x_arr.astype(object))
        if span is None:
            lim = ((RADIX - 1) * abs_x.sum(0)) // RADIX
        else:
            lim = (span.astype(object) @ abs_x) // RADIX
        if z.ndim == 1:
            lead = np.asarray(_resolve_col(w.b, c, z, int(lim)))
        else:
            ids = np.flatnonzero(need)
            for col in ids:
                lead[col] = _resolve_col(w.b, c[:, col], z[:, col], int(lim[col]))
    return lead, need
