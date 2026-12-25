# Y-int32 experimental plan · 25 December 2026

P. C. O'Brien proposed extending his Y-int8 and Y-int16 two-plane representation to signed 32-bit words (`Y-int32`), both as a 64-bit exact fixed-point representation and as a selective-precision 32-bit certificate layer over 64-bit Bitboard Generating Function (BGF) masks. This plan precedes running the benchmarks.

## Representation

$$q = 2^{32} A + B + \text{bias}, \qquad A, B \in [-2^{31}, 2^{31}-1], \qquad \text{bias} \in \{0, 2^{31}\}$$

- **Y0 (`bias = 0`)**: covers $[-2^{63} - 2^{31},\; 2^{63} - 2^{31} - 1]$; residual $B$ centred on coarse word $A$.
- **YC (`bias = 2^{31}`)**: exact bijection with signed `INT64`, $[-2^{63},\; 2^{63} - 1]$.
- **Default scale**: $2^{62}$ (62 fractional bits — 9 bits finer than IEEE-754 `float64`'s 53-bit significand, in the same 8 bytes/element footprint as `INT64`).
- **Bitboard selective-precision mode (`Yint32Mask`)**: splits a 64-bit BGF mask $B(2) = \sum_{n=0}^{63} a_n 2^n$ into $(B_{\mathrm{low}}, B_{\mathrm{high}}) \in (\text{uint32})^2$ with 32-bit exact certificates:
  - Rejection: $C = B_{\mathrm{low}} \lor B_{\mathrm{high}} \implies (C_A \land C_B = 0 \Rightarrow A \land B = 0)$.
  - Saturation: $D = B_{\mathrm{low}} \land B_{\mathrm{high}} \implies (D = \text{0xFFFFFFFF} \Rightarrow B = G(2))$.

## Fair experimental controls

1. **Same compiler, flags, hardware, warm-up, batch sizes and measurement methodology.** Every native C++17 kernel compiles in one shared library (`g++ -O3 -std=c++17 -march=native`) with identical tile tuning (`tile in {1, 2, 4, 8}`) and 33 shuffled interleaved rounds after warm-up.
2. **Half-width and equal-precision controls side by side:**
   - Ordinary `INT32` (half-width control, AVX2 `vpmuldq`).
   - Conventional `INT64` (equal-precision control, exact `__int128` accumulator).
   - `Y-int32` (`Y0`, `YC` full scores, `two-pass`, and certified `fixed` winner).
3. **Zero control contamination:** Controls remain standard unmodified `INT32` and `INT64` without borrowing Y-int32's prepared planes or early-exit certificate.
4. **Workloads:**
   - Exact frozen inputs from the Y-int8/Y-int16 study (`../Y-int16/research/inputs.npz`: 1,797 Digits, 4,000 Letters, 512×512 Camera and Astronaut images).
   - Synthetic wide-dynamic-range shapes `128→64`, `512→32`, `2048→32`, `4096→1024`.
   - Sub-FP64 dynamic-range precision audit (weights spanning $10^0$ down to $2^{-62}$).
   - Lossless `Y32P` Zstandard archive storage and selective threshold queries across all 7 packet kinds (`native`, `words`, `Y`, `shuffle`, `Y_shuffle`, `groups`, `Y_groups`).
   - Real 64-bit BGF chess endgame bitboard distributions (`KQK` and `KRK` propagation waves from Blunderbust) measuring `Yint32Mask` exact 32-bit rejection and saturation certificate rates.
