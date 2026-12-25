// Y-int32 by P. C. O'Brien. Native C++17 SIMD (AVX2/SSE4.1/NEON) + __int128 kernels.
// Modes:
//   0 : Ordinary INT32 weights (half-width control) -> exact int64/int128 numerator
//   1 : Conventional INT64 weights (equal-precision control) -> exact __int128 numerator
//   2 : Y-int32 (A, B) fused two-plane AVX2 -> exact __int128 numerator = 2^32*(A.x) + (B.x) + bias*sum(x)
//   3 : Y-int32 certified fixed-bound winner -> evaluates A only; touches B only on uncertified rows
//   4 : Y-int32 two-pass sequential planes (A pass then B pass, avoiding L1D aliasing)
// Outputs: scores stored as (lo_u64, hi_i64) pairs per element (exact 128-bit two's complement),
//          or leaders as int32_t winner indices.
#include <cstdint>
#include <climits>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using I32 = int32_t;
using I64 = int64_t;
using U64 = uint64_t;
using I128 = __int128;

constexpr I128 RADIX128 = (I128(1) << 32);

#if defined(__AVX2__)
#include <immintrin.h>
constexpr int STEP = 8;
inline I64 reduce64_128(__m128i a) {
    return _mm_cvtsi128_si64(_mm_add_epi64(a, _mm_srli_si128(a, 8)));
}
inline I64 reduce64_256(__m256i v) {
    return reduce64_128(_mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
inline __m256i mul32_accum(__m256i acc, __m256i x, const I32* w) {
    __m256i wv = _mm256_loadu_si256((const __m256i*)w);
    // Even lanes (0, 2, 4, 6) and odd lanes (1, 3, 5, 7) via native signed 32x32->64 vpmuldq
    __m256i p_even = _mm256_mul_epi32(x, wv);
    __m256i p_odd  = _mm256_mul_epi32(_mm256_srli_epi64(x, 32), _mm256_srli_epi64(wv, 32));
    return _mm256_add_epi64(acc, _mm256_add_epi64(p_even, p_odd));
}
inline I64 dot_i32_row(const I32* x, const I32* w, int k) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + STEP <= k; i += STEP) {
        __m256i xv = _mm256_loadu_si256((const __m256i*)(x + i));
        acc = mul32_accum(acc, xv, w + i);
    }
    I64 s = reduce64_256(acc);
    for (; i < k; ++i) s += I64(x[i]) * I64(w[i]);
    return s;
}
#elif defined(__SSE4_1__)
#include <smmintrin.h>
constexpr int STEP = 4;
inline I64 reduce64_128(__m128i a) {
    return _mm_cvtsi128_si64(_mm_add_epi64(a, _mm_srli_si128(a, 8)));
}
inline __m128i mul32_accum(__m128i acc, __m128i x, const I32* w) {
    __m128i wv = _mm_loadu_si128((const __m128i*)w);
    __m128i p_even = _mm_mul_epi32(x, wv);
    __m128i p_odd  = _mm_mul_epi32(_mm_srli_epi64(x, 32), _mm_srli_epi64(wv, 32));
    return _mm_add_epi64(acc, _mm_add_epi64(p_even, p_odd));
}
inline I64 dot_i32_row(const I32* x, const I32* w, int k) {
    __m128i acc = _mm_setzero_si128();
    int i = 0;
    for (; i + STEP <= k; i += STEP) {
        __m128i xv = _mm_loadu_si128((const __m128i*)(x + i));
        acc = mul32_accum(acc, xv, w + i);
    }
    I64 s = reduce64_128(acc);
    for (; i < k; ++i) s += I64(x[i]) * I64(w[i]);
    return s;
}
#else
constexpr int STEP = 4;
inline I64 dot_i32_row(const I32* x, const I32* w, int k) {
    I64 s = 0;
    for (int i = 0; i < k; ++i) s += I64(x[i]) * I64(w[i]);
    return s;
}
#endif

// Exact int64 * int32 -> __int128 dot product (x86 AVX2 lacks native 64x64->128 SIMD)
template<int T>
inline void group_i64(int j, int k, const I32* x, const I64* q, I128* dst) {
    I128 acc[T];
    for (int r = 0; r < T; ++r) acc[r] = 0;
    for (int i = 0; i < k; ++i) {
        I128 xv = I128(x[i]);
        for (int r = 0; r < T; ++r) {
            acc[r] += xv * I128(q[(j + r) * k + i]);
        }
    }
    for (int r = 0; r < T; ++r) dst[j + r] = acc[r];
}

template<int M, int T>
inline void group_i32(int j, int k, const I32* x, const I32* a, const I32* b, I64* dst_a, I64* dst_b) {
#if defined(__AVX2__)
    __m256i ha[T], hb[T];
    for (int r = 0; r < T; ++r) {
        ha[r] = _mm256_setzero_si256();
        if constexpr (M == 2) hb[r] = _mm256_setzero_si256();
    }
    for (int i = 0; i < k; i += STEP) {
        __m256i xv = _mm256_loadu_si256((const __m256i*)(x + i));
        for (int r = 0; r < T; ++r) {
            int idx = (j + r) * k + i;
            ha[r] = mul32_accum(ha[r], xv, a + idx);
            if constexpr (M == 2) hb[r] = mul32_accum(hb[r], xv, b + idx);
        }
    }
    for (int r = 0; r < T; ++r) {
        dst_a[j + r] = reduce64_256(ha[r]);
        if constexpr (M == 2) dst_b[j + r] = reduce64_256(hb[r]);
    }
#elif defined(__SSE4_1__)
    __m128i ha[T], hb[T];
    for (int r = 0; r < T; ++r) {
        ha[r] = _mm_setzero_si128();
        if constexpr (M == 2) hb[r] = _mm_setzero_si128();
    }
    for (int i = 0; i < k; i += STEP) {
        __m128i xv = _mm_loadu_si128((const __m128i*)(x + i));
        for (int r = 0; r < T; ++r) {
            int idx = (j + r) * k + i;
            ha[r] = mul32_accum(ha[r], xv, a + idx);
            if constexpr (M == 2) hb[r] = mul32_accum(hb[r], xv, b + idx);
        }
    }
    for (int r = 0; r < T; ++r) {
        dst_a[j + r] = reduce64_128(ha[r]);
        if constexpr (M == 2) dst_b[j + r] = reduce64_128(hb[r]);
    }
#else
    for (int r = 0; r < T; ++r) {
        dst_a[j + r] = dot_i32_row(x, a + (j + r) * k, k);
        if constexpr (M == 2) dst_b[j + r] = dot_i32_row(x, b + (j + r) * k, k);
    }
#endif
}

template<int M, int T>
inline void prod_i32(int n, int k, const I32* x, const I32* a, const I32* b, I64* dst_a, I64* dst_b) {
    int j = 0;
    for (; j + T <= n; j += T) group_i32<M, T>(j, k, x, a, b, dst_a, dst_b);
    if constexpr (T != 1) {
        for (; j < n; ++j) group_i32<M, 1>(j, k, x, a, b, dst_a, dst_b);
    }
}

template<int T>
inline void prod_i64(int n, int k, const I32* x, const I64* q, I128* dst) {
    int j = 0;
    for (; j + T <= n; j += T) group_i64<T>(j, k, x, q, dst);
    if constexpr (T != 1) {
        for (; j < n; ++j) group_i64<1>(j, k, x, q, dst);
    }
}

inline void write_i128(U64* out_lo, I64* out_hi, int idx, I128 v) {
    out_lo[idx] = static_cast<U64>(v);
    out_hi[idx] = static_cast<I64>(v >> 64);
}

template<int M, int T>
__attribute__((noinline)) int run_kernel(
    int batch, int n, int k,
    const I32* x, const I32* a, const I32* b, const I64* q,
    I64 bias, I64 gap_limit,
    U64* scores_lo, I64* scores_hi, I32* leaders, I64* scratch_a, I64* scratch_b, I128* scratch_128
) {
    int certified = 0;
    for (int u = 0; u < batch; ++u, x += k) {
        if constexpr (M == 0) {
            // Half-width INT32 control
            prod_i32<0, T>(n, k, x, a, nullptr, scratch_a, nullptr);
            if (leaders) {
                int w = 0;
                for (int j = 1; j < n; ++j) if (scratch_a[j] > scratch_a[w]) w = j;
                leaders[u] = w;
            } else {
                for (int j = 0; j < n; ++j) write_i128(scores_lo, scores_hi, u * n + j, I128(scratch_a[j]));
            }
        } else if constexpr (M == 1) {
            // Equal-precision INT64 control
            prod_i64<T>(n, k, x, q, scratch_128);
            if (leaders) {
                int w = 0;
                for (int j = 1; j < n; ++j) if (scratch_128[j] > scratch_128[w]) w = j;
                leaders[u] = w;
            } else {
                for (int j = 0; j < n; ++j) write_i128(scores_lo, scores_hi, u * n + j, scratch_128[j]);
            }
        } else if constexpr (M == 2 || M == 4) {
            // Y-int32 full scores or winner (M=2 fused, M=4 two-pass sequential)
            if constexpr (M == 2) {
                prod_i32<2, T>(n, k, x, a, b, scratch_a, scratch_b);
            } else {
                prod_i32<0, T>(n, k, x, a, nullptr, scratch_a, nullptr);
                prod_i32<0, T>(n, k, x, b, nullptr, scratch_b, nullptr);
            }
            if (leaders) {
                int w = 0;
                I128 best_v = I128(scratch_a[0]) * RADIX128 + I128(scratch_b[0]);
                for (int j = 1; j < n; ++j) {
                    I128 v = I128(scratch_a[j]) * RADIX128 + I128(scratch_b[j]);
                    if (v > best_v) { best_v = v; w = j; }
                }
                leaders[u] = w;
            } else {
                I128 bias_term = 0;
                if (bias != 0) {
                    I64 sx = 0;
                    for (int i = 0; i < k; ++i) sx += x[i];
                    bias_term = I128(sx) * I128(bias);
                }
                for (int j = 0; j < n; ++j) {
                    I128 v = I128(scratch_a[j]) * RADIX128 + I128(scratch_b[j]) + bias_term;
                    write_i128(scores_lo, scores_hi, u * n + j, v);
                }
            }
        } else if constexpr (M == 3) {
            // Y-int32 certified fixed-bound winner: read plane B ONLY when coarse gap <= gap_limit
            prod_i32<0, T>(n, k, x, a, nullptr, scratch_a, nullptr);
            int w = 0;
            I64 second = INT64_MIN;
            for (int j = 1; j < n; ++j) {
                if (scratch_a[j] > scratch_a[w]) { second = scratch_a[w]; w = j; }
                else if (scratch_a[j] > second) { second = scratch_a[j]; }
            }
            const I128 floor_a = I128(scratch_a[w]) - I128(gap_limit);
            if (I128(second) < floor_a) {
                certified++;
            } else {
                bool have = false;
                I128 best_v = 0;
                int best_w = 0;
                for (int j = 0; j < n; ++j) {
                    if (I128(scratch_a[j]) >= floor_a) {
                        I64 bj = dot_i32_row(x, b + j * k, k);
                        I128 v = I128(scratch_a[j]) * RADIX128 + I128(bj);
                        if (!have || v > best_v) { best_v = v; best_w = j; have = true; }
                    }
                }
                w = best_w;
            }
            leaders[u] = w;
        }
    }
    return certified;
}

API int y32step() { return STEP; }

API int y32(
    int mode, int tile, int batch, int n, int k,
    const I32* x, const I32* a, const I32* b, const I64* q,
    I64 bias, I64 gap_limit,
    U64* scores_lo, I64* scores_hi, I32* leaders,
    I64* scratch_a, I64* scratch_b, void* scratch_128
) {
    if (k <= 0 || (k % STEP) != 0 || batch <= 0 || n <= 0) return -1;
    if (mode == 3 && (!leaders || n < 2)) return -1;
    auto* s128 = static_cast<I128*>(scratch_128);
#define DO_T(M, T) case T: return run_kernel<M, T>(batch, n, k, x, a, b, q, bias, gap_limit, scores_lo, scores_hi, leaders, scratch_a, scratch_b, s128)
#define DO_M(M) case M: switch (tile) { DO_T(M, 1); DO_T(M, 2); DO_T(M, 4); DO_T(M, 8); default: return -1; }
    switch (mode) {
        DO_M(0);
        DO_M(1);
        DO_M(2);
        DO_M(3);
        DO_M(4);
        default: return -1;
    }
#undef DO_M
#undef DO_T
}
