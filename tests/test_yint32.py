"""Comprehensive test suite for P. C. O'Brien's Y-int32 package."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import yint32 as y
from yint32 import archive, bitboard, cli, native


def test_code_limits_and_split_join_roundtrip():
    lo0, hi0 = y.code_limits(0)
    loc, hic = y.code_limits(y.HALF)
    assert lo0 == -(1 << 63) - (1 << 31)
    assert hi0 == (1 << 63) - (1 << 31) - 1
    assert loc == -(1 << 63)
    assert hic == (1 << 63) - 1

    # Boundary values including Y0's extra negative tail and full signed int64 for YC
    vals_y0 = np.array([lo0, -(1 << 63), -(1 << 31), -1, 0, 1, (1 << 31) - 1, (1 << 31), hi0], dtype=object)
    a0, b0 = y.split(vals_y0, bias=0)
    assert a0.dtype == np.int32 and b0.dtype == np.int32
    rec0 = y.join(a0, b0, bias=0, exact_object=True)
    assert list(rec0) == list(vals_y0)

    vals_yc = np.array([loc, -(1 << 32), -1, 0, 1, (1 << 31), hic], dtype=np.int64)
    ac, bc = y.split(vals_yc, bias=y.HALF)
    recc = y.join(ac, bc, bias=y.HALF)
    assert recc.dtype == np.int64
    assert np.array_equal(recc, vals_yc)


def test_sub_int32_weight_and_exact_decimal_precision():
    # Analogous to Phil's Y-int8 0.0037291 motivation: a tiny weight that vanishes in INT32 at scale 2^30
    tiny = 1e-12
    w = y.quantize([tiny, 0.25, -0.5], scale=y.DEFAULT_SCALE, bias=0, exact_decimal=True)
    assert int(w.a[0]) == 0
    assert int(w.b[0]) != 0
    assert abs(float(w.values()[0]) - tiny) < 1e-18
    assert float(w.values()[1]) == 0.25
    assert float(w.values()[2]) == -0.5


def test_arithmetic_and_certified_argmax():
    rng = np.random.default_rng(20261225)
    w_f = rng.normal(size=(12, 32))
    x = rng.integers(-64, 65, size=(32, 80), dtype=np.int32)
    for bias in (0, y.HALF):
        w = y.Yint32.fit(w_f, bias=bias)
        scores_exact = w.dot_exact(x)
        scores_fast = w.dot_codes(x)
        assert np.array_equal(scores_exact, scores_fast)
        ref_win = np.array([int(np.argmax(scores_exact[:, j])) for j in range(x.shape[1])])
        win, need = w.argmax(x, tight=True)
        assert np.array_equal(win, ref_win)
        # Almost all columns should certify from the 32-bit coarse plane A alone!
        assert int((~need).sum()) == x.shape[1]

    # Constructed near-tie where coarse plane A ties and residual plane B breaks the tie
    a = np.array([[10, 0], [10, 0]], dtype=np.int32)
    b = np.array([[5, 0], [100, 0]], dtype=np.int32)
    w_tie = y.Yint32(a, b, scale=1.0, bias=0)
    x_tie = np.array([[1], [0]], dtype=np.int32)
    win, need = w_tie.argmax(x_tie, tight=True)
    assert bool(need[0]) is True
    assert int(win[0]) == 1


def test_add_sub_and_thresholds():
    w1 = y.encode([10, -(1 << 31), (1 << 32) + 5], scale=1.0, bias=0)
    w2 = y.encode([20, (1 << 31) - 1, -(1 << 32) + 7], scale=1.0, bias=0)
    s = w1 + w2
    d = w1 - w2
    assert list(s.codes(exact_object=True)) == [30, -1, 12]
    assert list(d.codes(exact_object=True)) == [-10, -(1 << 32) + 1, (1 << 33) - 2]

    mask, reads = s.abs_ge(12)
    assert list(mask) == [True, False, True]
    assert reads >= 0


def test_bitboard_yint32_mask_certificates():
    rng = np.random.default_rng(7)
    # Mix empty, full, sparse, and dense 64-bit BGF bitboards
    raw_a = np.concatenate([
        np.array([0, 0xFFFFFFFFFFFFFFFF, 0x00000000FFFFFFFF, 0xFFFFFFFF00000000], dtype=np.uint64),
        rng.integers(0, 1 << 63, size=500, dtype=np.uint64) & rng.integers(0, 1 << 63, size=500, dtype=np.uint64) & rng.integers(0, 1 << 63, size=500, dtype=np.uint64),
    ])
    raw_b = np.concatenate([
        np.array([0xFFFFFFFFFFFFFFFF, 0, 0xFFFFFFFF00000000, 0x00000000FFFFFFFF], dtype=np.uint64),
        rng.integers(0, 1 << 63, size=500, dtype=np.uint64) & rng.integers(0, 1 << 63, size=500, dtype=np.uint64) & rng.integers(0, 1 << 63, size=500, dtype=np.uint64),
    ])
    ma = bitboard.pack_bgf_masks(raw_a)
    mb = bitboard.pack_bgf_masks(raw_b)
    assert np.array_equal(ma.to_uint64(), raw_a)
    assert bool(ma.empty_mask()[0]) is True
    assert bool(ma.saturated_mask()[1]) is True

    disjoint_cert, residual_reads = ma.certify_disjoint(mb)
    exact_prod, exact_reads = ma.exact_and(mb)
    ref_prod = raw_a & raw_b
    assert np.array_equal(exact_prod, ref_prod)
    # Zero false negatives: every certified disjoint entry truly has A & B == 0
    assert np.all(ref_prod[disjoint_cert] == 0)
    assert residual_reads == exact_reads < len(raw_a)


def test_native_avx2_int128_matches_exact(tmp_path: Path):
    dll = native.build(tmp_path)
    lib = native.library(dll)
    rng = np.random.default_rng(1234)
    w_f = rng.normal(size=(16, 40))
    x = rng.integers(-64, 65, size=(32, 40), dtype=np.int32)

    for bias in (0, y.HALF):
        wy = y.Yint32.fit(w_f, bias=bias)
        ref = wy.dot_exact(x.T).T  # (batch, N)
        ref_win = np.array([int(np.argmax(ref[u])) for u in range(len(x))], dtype=np.int32)

        # Y-int32 fused, two-pass, and certified fixed winner
        m_y = native.NativeMatrix32(lib, wy)
        for tile in (1, 2, 4, 8):
            sc_fused = m_y.run(x, task="scores", tile=tile, two_pass=False)
            sc_twopass = m_y.run(x, task="scores", tile=tile, two_pass=True)
            assert np.array_equal(sc_fused, ref)
            assert np.array_equal(sc_twopass, ref)
            w_full = m_y.run(x, task="winner", tile=tile)
            fn_fixed = m_y.prepare(x, task="fixed", tile=tile)
            certs = fn_fixed()
            assert np.array_equal(w_full, ref_win)
            assert np.array_equal(fn_fixed.output, ref_win)
            assert certs == len(x)

        # Equal-precision INT64 control
        if bias == y.HALF:
            q64 = wy.to_int64()
            m_i64 = native.NativeMatrix32(lib, q64)
            assert np.array_equal(m_i64.run(x, task="scores", tile=4), ref)
            assert np.array_equal(m_i64.run(x, task="winner", tile=4), ref_win)

    # Half-width INT32 control
    w32 = rng.integers(-100000, 100000, size=(16, 40), dtype=np.int32)
    m_i32 = native.NativeMatrix32(lib, w32)
    ref32 = (x.astype(np.int64) @ w32.astype(np.int64).T).astype(object)
    assert np.array_equal(m_i32.run(x, task="scores", tile=4), ref32)


def test_archive_all_kinds_and_selective_queries(tmp_path: Path):
    rng = np.random.default_rng(42)
    q64 = (rng.normal(scale=1e14, size=8192)).astype(np.int64)
    q64[0] = -(1 << 63)
    q64[1] = (1 << 63) - 1
    q64[2] = 0
    q64[3] = 1 << 32
    q64[4] = -(1 << 32)
    threshold = int(1e14)
    ref_mask = np.abs(q64.astype(object)) >= threshold
    ref_count = int(ref_mask.sum())

    for kind in archive.KINDS:
        if kind.startswith("Y"):
            # Clip max to Y0 upper limit for Y-kinds
            data = np.clip(q64, -(1 << 63), (1 << 63) - (1 << 31) - 1)
            rm = np.abs(data.astype(object)) >= threshold
            rc = int(rm.sum())
        else:
            data = q64
            rm, rc = ref_mask, ref_count
        pkt = archive.encode(data, kind=kind)
        with archive.Archive(pkt) as ar:
            assert np.array_equal(ar.codes(), data)
        with archive.Archive(pkt) as ar_q:
            assert ar_q.count(threshold) == rc
            if ar_q.grouped:
                # Selective count query must read strictly less than the full packet
                assert ar_q.bytes_read < ar_q.size
        with archive.Archive(pkt) as ar_m:
            assert np.array_equal(ar_m.mask(threshold), rm)

    # CLI roundtrip
    raw_in = tmp_path / "in.i64"
    pkt_path = tmp_path / "out.y32"
    raw_out = tmp_path / "restored.i64"
    q64.astype("<i8").tofile(raw_in)
    cli.main(["pack", str(raw_in), str(pkt_path), "--kind", "groups"])
    cli.main(["unpack", str(pkt_path), str(raw_out)])
    assert np.array_equal(np.fromfile(raw_out, dtype="<i8"), q64)


def test_torch_ylinear32():
    torch = pytest.importorskip("torch")
    from yint32.torch import YLinear32, convert

    torch.manual_seed(0)
    lin = torch.nn.Linear(16, 8, dtype=torch.float64)
    yl = YLinear32.from_float(lin, code_bias=y.HALF)
    x = torch.randn(5, 16, dtype=torch.float64)
    ref = lin(x)
    got = yl(x)
    assert torch.allclose(got, ref, atol=1e-12, rtol=1e-12)

    seq = torch.nn.Sequential(torch.nn.Linear(16, 8, dtype=torch.float64))
    c = convert(seq, code_bias=0)
    assert isinstance(c[0], YLinear32)
