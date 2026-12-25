"""Y-int32 selective-precision representation for 64-bit Bitboard Generating Function masks.

Origin: P. C. O'Brien (25 December 2026), unifying Y-int32 with the Bitboard Generating Function:
    G(x) = sum_{n=0}^{63} x^n = (1 - x^64) / (1 - x),   B(2) = sum_{n=0}^{63} a_n 2^n in uint64.

Splitting a 64-bit BGF mask B into two 32-bit halves (low, high) defines two 32-bit certificates:
  1. Coarse occupancy summary (exact rejection certificate):
         C = B_low | B_high
         C_A & C_B == 0  ==>  A & B == 0   (zero false negatives; resolves disjointness in 32 bits)
  2. Coarse saturation summary (exact full-board certificate):
         D = B_low & B_high
         D == 0xFFFFFFFF ==>  B == G(2) = 0xFFFFFFFFFFFFFFFF
         (resolves saturated/completely-proven words in 32 bits without touching residuals)

Furthermore, the residual bitboard (e.g., B_high, or the disambiguation word B_low ^ B_high)
is itself a 32-bit bitboard, so algebraic operations can decide when residual reads are needed.
"""
from __future__ import annotations

import numpy as np

FULL32 = np.uint32(0xFFFFFFFF)
FULL64 = np.uint64(0xFFFFFFFFFFFFFFFF)


class Yint32Mask:
    """Selective-precision 32-bit primary + residual representation of uint64 BGF bitboards."""

    __slots__ = ("coarse", "full", "low", "high")

    def __init__(self, low: np.ndarray, high: np.ndarray):
        self.low = np.asarray(low, dtype=np.uint32)
        self.high = np.asarray(high, dtype=np.uint32)
        if self.low.shape != self.high.shape:
            raise ValueError("low and high uint32 planes must match shape")
        # 32-bit exact certificates:
        self.coarse = self.low | self.high  # C: exact zero-intersection certificate
        self.full = self.low & self.high    # D: exact all-ones (G(2)) saturation certificate

    @classmethod
    def from_uint64(cls, masks: np.ndarray) -> "Yint32Mask":
        u = np.asarray(masks, dtype=np.uint64)
        low = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        high = (u >> np.uint64(32)).astype(np.uint32)
        return cls(low, high)

    def to_uint64(self) -> np.ndarray:
        return self.low.astype(np.uint64) | (self.high.astype(np.uint64) << np.uint64(32))

    @property
    def shape(self):
        return self.low.shape

    @property
    def primary_nbytes(self) -> int:
        return self.coarse.nbytes

    @property
    def total_nbytes(self) -> int:
        return self.low.nbytes + self.high.nbytes

    def empty_mask(self) -> np.ndarray:
        """Exact 32-bit check: C == 0 <=> B == 0."""
        return self.coarse == 0

    def saturated_mask(self) -> np.ndarray:
        """Exact 32-bit check: D == 0xFFFFFFFF <=> B == G(2)."""
        return self.full == FULL32

    def half_pure_mask(self) -> np.ndarray:
        """Words where low == high (zero ambiguity between halves: C == D)."""
        return self.coarse == self.full

    def certify_disjoint(self, other: "Yint32Mask") -> tuple[np.ndarray, int]:
        """Return (certified_disjoint_bool, residual_reads_needed).

        Whenever (C_A & C_B) == 0, A & B == 0 is proved strictly from 32-bit primary words.
        """
        ambiguous = (self.coarse & other.coarse) != 0
        return ~ambiguous, int(np.count_nonzero(ambiguous))

    def exact_and(self, other: "Yint32Mask") -> tuple[np.ndarray, int]:
        """Compute exact uint64 A & B, touching full 64-bit planes only on ambiguous indices."""
        ambiguous = (self.coarse & other.coarse) != 0
        out = np.zeros(self.shape, dtype=np.uint64)
        idx = np.flatnonzero(ambiguous)
        if idx.size:
            lo = self.low.ravel()[idx] & other.low.ravel()[idx]
            hi = self.high.ravel()[idx] & other.high.ravel()[idx]
            out.ravel()[idx] = lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))
        return out, int(idx.size)


def pack_bgf_masks(masks: np.ndarray) -> Yint32Mask:
    return Yint32Mask.from_uint64(masks)


def certify_disjoint(a: Yint32Mask, b: Yint32Mask) -> tuple[np.ndarray, int]:
    return a.certify_disjoint(b)


def exact_and(a: Yint32Mask, b: Yint32Mask) -> tuple[np.ndarray, int]:
    return a.exact_and(b)
