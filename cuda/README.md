# fbcu

CUDA matrix kernels over GGUF-style quantized weights, used by Flashbang for every quantized weight matrix (the
dense layers, the lm head and the experts): `C[M x N] (f32) = A[M x K] * W[N x K]^T`, with W in its raw GGUF blocks
and A in f32, quantized on the GPU to int8. All integer weight formats of `src/formats/` are supported (`cu_supported`);
float weights (f32, f16, bf16) use `op_gemvf` in `rt/ops.cu` instead.

## API (`fbcu.h`)

```
cu_init()                                     once per device: the IQ codebooks, the split-K workspace
cu_quant(w, A, M, K, act)                     A -> int8 activations for weight type w (M * K % 256 == 0)
cu_gemm(w, W, ldw, act, C, M, N, K, path)     CU_AUTO: GEMV for M <= 8, else the tensor-core GEMM
cu_gemv_grouped(w, W, ldw, wstride, ng, gslot, off, rows, gmax, act, C, N, K)
                                              MoE: group g multiplies the matrix at W + gslot[g] * wstride with the
                                              activation rows off[g] .. off[g + 1] (through rows[]); ng on the device
```

Kernels launch on the calling thread's default stream. The engine builds `fbcu.cu` with `--default-stream
per-thread`, so each GPU lane's kernels go to its own stream, and all launches go through `cu_launch`
(`launch.h`), so CUDA graph capture (`rt/graphs.h`) sees them; `cu_mark` there splits a recording into branches that
run concurrently (the MMA's split-K workspace is one per device: no two branches may use it). W must be 16-byte
aligned with 16 bytes of readable tail padding.

## Kernels (`fbcu.cu`)

- **Decoders**: one per format, 32 elements -> int8 words + scales, mirroring the scalar `dec_ref` of
  `src/formats`, so results match the CPU reference up to fp32 summation order. All word-level: funnel-shift loads
  for 2-byte aligned blocks, borrow-free byte subtracts, bit and nibble spreading by multiplies, `__byte_perm`
  16-entry tables, signs applied per word.
- **Activations** (`cu_quant`): int8 with one scale per span of one float weight scale (32, or 64-256 for K-quants,
  IQ, q1_0, q2_0 and ternary formats), plus `scale * sum` per min group for formats with mins. The GEMM can then sum
  whole spans as integers.
- **GEMV** (`k_gemv`, M <= 8 rows per pass): one warp per output row of W. Each step copies the row's next 1024
  elements into shared memory with 16-byte loads; lane l decodes chunk l and `dp4a`s it against each activation
  row.
- **5-8 rows** (`k_gemv_w`): two W rows per warp, each activation chunk loaded once for both (at 8 rows the
  activation loads, not the weights, bound `k_gemv`).
- **Grouped GEMV** (`k_gemv_g`): the same warp loop per (expert group, two W rows) for the MoE experts.
- **GEMM** (`k_mma`, M > 8): 128 x 128 x 128 tiles (or 32 x 128 x 128: `CU_MMA32`, `cu_mma_grouped`'s `bm`), 8 warps
  of 64 x 32 (16 x 32), `mma.sync` int8 (m16n8k32 / m16n8k16),
  `ldmatrix`. Raw W blocks are staged in shared memory with `cp.async`, prefetched under the previous step's MMA (A
  double buffered), and decoded there. int32 sums run over each span of one float scale, adding integer sub-scales
  with one IMAD per group; one fp32 multiply-add per output and span. Formats with a float scale per 32 elements
  pay that per 32, which is what limits them. With too few output tiles to fill the GPU, K is split over blocks
  and `k_ksum` adds the partial sums.

## Performance notes

- GEMV is memory-bound for 4-8 bit formats on GPUs at full clocks; on power-capped GPUs the SM clock drops under
  GEMV and decode instructions per byte set the speed.
- GEMM time is flat for M = 9..128 (one 128-row tile). Flashbang therefore uses GEMV passes up to 16 rows (32 for
  outputs up to 4096 wide) and the MMA above (`qfn::Model::gemm`); Inkling uses the 32-row tiles for 9-32 rows
  (`ink::Model::gemm`: 12 streams of Q4 on a 3090 at 280 W, 284 -> 309 tok/s), the dense models for 5-32 rows
  (`dense::Model::gemm`: the 27B Q4 at 8 streams with depth-3 MTP drafts, 29.5 -> 40.3 tok/s a stream).
- GEMM is latency-bound: one 256-thread block per SM (128-row tiles), decode and MMA phases do not overlap. For full
  tiles, smaller tiles with two blocks per SM measured slower. For MoE groups of a few dozen rows they are faster:
  Inkling's prompt chunks give an expert 16 rows on average, and its grouped expert GEMM took 848 instead of 1405 us
  a call in 32-row tiles (a 3090 at 280 W, Q4's NVFP4 experts, 2K-token prompt).

## Standalone bench (`fbcu_bench.cpp`)

Build: `build.bat` (CUDA 11.2 + VS 2019 for nvcc, VS 2022 for the C++20 host code) -> `fbcu.exe`; Linux:
`./build.sh` (CUDA 12). It verifies sampled outputs against an fp64 reference from the scalar decoders and the GPU's
own quantized activations, then times each path.

```
fbcu                          all formats, M = 1, 8, 512, N = K = 4096
fbcu -d 1 -m 1 -n 262144      weight streaming on device 1 (keep W larger than L2 for DRAM numbers)
fbcu -w q4_K,q6_K -m 4096     tensor-core GEMM
fbcu -p gemv -m 16            force a path (GEMV runs 8 rows per pass)
```
