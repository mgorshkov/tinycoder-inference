# AMX

There is no AMX implementation in this tree, deliberately.

AMX is an int8/BF16 tile engine; the CPU kernels here are 4/6-bit K-quants and
i-quants whose reconstruction is a per-weight dequantise, and a tile copy plus
`tile_dpbusd` saves no arithmetic over the AVX2/AVX-512 paths already present.
The reasoning is recorded next to the code that would otherwise use it:

- `simd/avx512/SIMDMatMulVecAVX512.cpp` (`AMX is deliberately NOT used here`,
  and the i-quant note)
- `simd/avx2/SIMDMatMulVecAVX2Ffn.cpp` (NVFP4 / IQ1_S notes)

The `ENABLE_AMX` CMake option only adds `-mamx-*` flags; no file defines an AMX
kernel, so enabling it changes nothing today.
