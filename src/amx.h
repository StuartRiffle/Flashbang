#pragma once
#include "gemm.h"

// AMX: weights are packed per N panel into VNNI tile layout (once, reused for all M), activations
// are loaded straight from their row-major blocks.

namespace FB_NS {

// the tile configuration ldtilecfg reads (64 bytes)
struct alignas(64) TileCfg {
    uint8_t palette, start;   // palette 1; the row to restart from (0)
    uint8_t pad[14];
    uint16_t colsb[16];   // per tile: bytes per row
    uint8_t rows[16];     // per tile: rows
};

// bf16 tiles: 0-3 C (2x2), 4-5 A, 6-7 B
FB_INLINE void tile_cfg(int a_colsb, int b_rows) {
    TileCfg c{};
    c.palette = 1;
    for (int t = 0; t < 4; t++) {
        c.rows[t] = 16;
        c.colsb[t] = 64;
    }

    for (int t = 4; t < 6; t++) {
        c.rows[t] = 16;
        c.colsb[t] = (uint16_t)a_colsb;
    }

    for (int t = 6; t < 8; t++) {
        c.rows[t] = (uint8_t)b_rows;
        c.colsb[t] = 64;
    }

    _tile_loadconfig(&c);
}

template <class A> FB_INLINE float act_scale(const uint8_t* row, int k) {
    if constexpr (A::id == T_Q8_K)
        return A::blk(row, k).d;
    else
        return f16(A::blk(row, k).d);
}

template <class A> FB_INLINE const int8_t* act_qs(const uint8_t* row, int k) {
    return A::blk(row, k).qs + k % A::QK;
}

// rows [m0, m1) copied into a zero padded block of n rows
FB_INLINE const uint8_t* a_block(const GemmArgs& g, int m0, int n, const Buf& pad) {
    if (m0 + n <= g.m1)
        return g.A + (size_t)m0 * g.lda;

    memset(pad.p, 0, n * g.lda);
    memcpy(pad.p, g.A + (size_t)m0 * g.lda, (size_t)(g.m1 - m0) * g.lda);
    return pad.as<uint8_t>();
}

// int8: 16 x 16 output blocks over all K with the fp32 sums in registers. Per scale group one tile dot (C tiles
// alternate, so the vector epilogue of a group overlaps the next group's dot), then int32 -> fp32 with the
// scales. Deeper pipelines (4 C tiles), packed A strips and K blocking measured no faster: the per-group tile
// store and reload bound it. Tiles: 0, 1 C, 2, 3 A (16 rows x G bytes), 4, 5 B (G / 4 rows of 16 columns x 4 k).
FB_INLINE void tile_cfg_i8(int G) {
    TileCfg c{};
    c.palette = 1;
    for (int t = 0; t < 2; t++) {
        c.rows[t] = 16;
        c.colsb[t] = 64;
    }

    for (int t = 2; t < 4; t++) {
        c.rows[t] = 16;
        c.colsb[t] = (uint16_t)G;
    }

    for (int t = 4; t < 6; t++) {
        c.rows[t] = (uint8_t)(G / 4);
        c.colsb[t] = 64;
    }

    _tile_loadconfig(&c);
}

// panels of up to NBP columns, packed once (vectorized: 16 columns x 4 k per tile row, as the VNNI path) and
// used by every 16-row block; fewer rows than AMX_MIN take the VNNI path
template <class W, class A> void gemm_amx_i8(const GemmArgs& g) {
    constexpr int G = W::G, S = G / 4, TB = 16 * G, NBP = 256, AMX_MIN = 32;   // TB: bytes per B tile, G/4 rows x 64
    const int M = g.m1 - g.m0, ng = g.K / G, Mp = (M + 15) & ~15;
    if (M < AMX_MIN)
        return gemm_i8<W, A>(g);

    Buf sab(4 * (size_t)Mp * ng), smb(W::kMin ? 4 * (size_t)Mp * ng : 0);
    float *sa = sab.as<float>(), *sm = smb.as<float>();
    for (int i = 0; i < M; i++) {
        const uint8_t* row = g.A + (size_t)(g.m0 + i) * g.lda;
        for (int gr = 0; gr < ng; gr++) {
            sa[(size_t)i * ng + gr] = act_scale<A>(row, gr * G);
            if constexpr (W::kMin) {
                const int8_t* q = act_qs<A>(row, gr * G);
                int s = 0;
                for (int e = 0; e < G; e++)
                    s += q[e];
                sm[(size_t)i * ng + gr] = s * sa[(size_t)i * ng + gr];
            }
        }
    }

    Buf bpb((size_t)NBP / 16 * ng * TB), pad(16 * g.lda), swb(4 * (size_t)NBP * ng), mwb(W::kMin ? 4 * (size_t)NBP * ng : 0);
    uint8_t* bp = bpb.as<uint8_t>();
    float *sw = swb.as<float>(), *mw = mwb.as<float>();
    alignas(64) int32_t cb[2][16][16];
    alignas(64) float pan[16][NBP];
    alignas(64) float ts[16 * 8], tm[16 * 8];
    const __m512i idx = v_idx8();
    tile_cfg_i8(G);
    for (int n0 = g.n0; n0 < g.n1; n0 += NBP) {
        const int nb = imin(NBP, g.n1 - n0);
        for (int jv = 0; jv < nb / 16; jv++)   // B tiles of 16 columns, [jv][group]
            for (int k = 0; k < g.K; k += 32) {
                __m256i q[16];
                __m512i tr[8];
                for (int c = 0; c < 16; c++) {
                    __m256 s, m;
                    W::dec256(g.W + (size_t)(n0 + 16 * jv + c) * g.ldw, k, q[c], s, m);
                    _mm256_store_ps(ts + 8 * c, s);
                    if constexpr (W::kMin)
                        _mm256_store_ps(tm + 8 * c, m);
                }

                v_tr(q, tr);
                for (int h = 0; h < 32 / G; h++) {
                    const size_t gi = (size_t)jv * ng + k / G + h;
                    for (int u = 0; u < S; u++)
                        _mm512_store_si512(&bp[gi * TB + 64 * u], tr[h * S + u]);
                    _mm512_store_si512(&sw[gi * 16], v_gat(ts + h * S, idx));
                    if constexpr (W::kMin)
                        _mm512_store_si512(&mw[gi * 16], v_gat(tm + h * S, idx));
                }
            }
        for (int m0 = 0; m0 < M; m0 += 16) {
            const uint8_t* ab = a_block(g, g.m0 + m0, 16, pad);
            const float *sar = sa + (size_t)m0 * ng, *smr = sm + (W::kMin ? (size_t)m0 * ng : 0);
            for (int jv = 0; jv < nb / 16; jv++) {
                const uint8_t* bj = bp + (size_t)jv * ng * TB;
                const float *swj = sw + (size_t)jv * ng * 16, *mwj = mw + (W::kMin ? (size_t)jv * ng * 16 : 0);
                __m512 acc[16];
                for (int r = 0; r < 16; r++)
                    acc[r] = _mm512_setzero_ps();
                auto epi = [&](const int32_t(*c)[16], int gr) {
                    const __m512 sv = _mm512_load_ps(swj + 16 * gr);
                    __m512 mv = _mm512_setzero_ps();
                    if constexpr (W::kMin)
                        mv = _mm512_load_ps(mwj + 16 * gr);
                    for (int r = 0; r < 16; r++) {
                        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(c[r])),
                                                 _mm512_mul_ps(sv, _mm512_set1_ps(sar[(size_t)r * ng + gr])), acc[r]);
                        if constexpr (W::kMin)
                            acc[r] = _mm512_fmadd_ps(mv, _mm512_set1_ps(smr[(size_t)r * ng + gr]), acc[r]);
                    }
                };

                for (int gr = 0; gr < ng; gr += 2) {   // ng is even (K % 256 == 0)
                    _tile_loadd(2, act_qs<A>(ab, gr * G), (int)g.lda);
                    _tile_loadd(4, bj + (size_t)gr * TB, 64);
                    _tile_zero(0);
                    if constexpr (W::kSigned)
                        _tile_dpbssd(0, 2, 4);
                    else
                        _tile_dpbsud(0, 2, 4);
                    _tile_stored(0, cb[0], 64);
                    if (gr)
                        epi(cb[1], gr - 1);
                    _tile_loadd(3, act_qs<A>(ab, (gr + 1) * G), (int)g.lda);
                    _tile_loadd(5, bj + (size_t)(gr + 1) * TB, 64);
                    _tile_zero(1);
                    if constexpr (W::kSigned)
                        _tile_dpbssd(1, 3, 5);
                    else
                        _tile_dpbsud(1, 3, 5);
                    _tile_stored(1, cb[1], 64);
                    epi(cb[0], gr);
                }

                epi(cb[1], ng - 1);
                for (int r = 0; r < 16; r++)
                    _mm512_store_ps(&pan[r][16 * jv], acc[r]);
            }

            for (int i = 0; i < 16 && m0 + i < M; i++)
                store_row(g.out, pan[i], nb, g.C + (size_t)(g.m0 + m0 + i) * g.ldc + row_bytes(g.out, n0));
        }
    }

    _tile_release();
}

// A must be BF16; weights decode to fp32 and round to bf16 pairs (VNNI layout). Blocked for the caches: per panel
// of NBP columns and K block of 32 * KB, the packed weights (256 KB) stay in L2 and each 32-row A slice in L1
// while every 32-column sub of the panel uses it; C accumulates in acc (fp32, rows x NBP) across K blocks.
template <class W> void gemm_amx_bf16(const GemmArgs& g) {
    constexpr int NBP = 256, KB = 16;
    const int M = g.m1 - g.m0, nkb = g.K / 32, Mp = (M + 31) & ~31;
    Buf bpb(4 * (size_t)NBP / 32 * KB * 2 * 256), pad(32 * g.lda), accb(4 * (size_t)Mp * NBP);
    uint32_t* bp = bpb.as<uint32_t>();
    float* acc = accb.as<float>();
    tile_cfg(64, 16);
    for (int n0 = g.n0; n0 < g.n1; n0 += NBP) {
        const int nb = imin(NBP, g.n1 - n0), nsub = nb / 32;
        for (int kb0 = 0; kb0 < nkb; kb0 += KB) {
            const int nk = imin(KB, nkb - kb0);
            for (int jv = 0; jv < nb / 16; jv++) {   // 16 columns: tile half t of sub, bf16 pairs transposed to rows
                const int sub = jv / 2, t = jv % 2;
                for (int kb = 0; kb < nk; kb++) {
                    __m256i lo[16], hi[16];
                    for (int c = 0; c < 16; c++) {
                        fch f;
                        decf<W>(g.W + (size_t)(n0 + 16 * jv + c) * g.ldw, 32 * (kb0 + kb), f);
                        const __m512i x = (__m512i)_mm512_cvtne2ps_pbh(f.v[1], f.v[0]);
                        lo[c] = _mm512_castsi512_si256(x);
                        hi[c] = _mm512_extracti64x4_epi64(x, 1);
                    }

                    __m512i* dst = (__m512i*)&bp[((size_t)(sub * KB + kb) * 2 + t) * 256];
                    v_tr(lo, dst);
                    v_tr(hi, dst + 8);
                }
            }

            for (int m0 = 0; m0 < M; m0 += 32) {
                const uint8_t* ab = a_block(g, g.m0 + m0, 32, pad) + 64 * (size_t)kb0;
                for (int sub = 0; sub < nsub; sub++) {
                    float* c = acc + (size_t)m0 * NBP + 32 * sub;
                    if (kb0) {
                        _tile_loadd(0, c, 4 * NBP);
                        _tile_loadd(1, c + 16, 4 * NBP);
                        _tile_loadd(2, c + 16 * NBP, 4 * NBP);
                        _tile_loadd(3, c + 16 * NBP + 16, 4 * NBP);
                    } else {
                        _tile_zero(0);
                        _tile_zero(1);
                        _tile_zero(2);
                        _tile_zero(3);
                    }

                    for (int kb = 0; kb < nk; kb++) {
                        const uint32_t* b0 = &bp[(size_t)(sub * KB + kb) * 2 * 256];
                        _tile_loadd(4, ab + 64 * (size_t)kb, (int)g.lda);
                        _tile_loadd(5, ab + 16 * g.lda + 64 * (size_t)kb, (int)g.lda);
                        _tile_loadd(6, b0, 64);
                        _tile_loadd(7, b0 + 256, 64);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                        _tile_dpbf16ps(2, 5, 6);
                        _tile_dpbf16ps(3, 5, 7);
                    }

                    _tile_stored(0, c, 4 * NBP);
                    _tile_stored(1, c + 16, 4 * NBP);
                    _tile_stored(2, c + 16 * NBP, 4 * NBP);
                    _tile_stored(3, c + 16 * NBP + 16, 4 * NBP);
                }
            }
        }

        for (int i = 0; i < M; i++)
            store_row(g.out, acc + (size_t)i * NBP, nb, g.C + (size_t)(g.m0 + i) * g.ldc + row_bytes(g.out, n0));
    }

    _tile_release();
}

inline int reg_amx_kernels(Kernel* ks, int isa, uint32_t need) {
    int n = 0;
    for_each(WeightTypes{}, [&]<class W>() {
        if constexpr (W::kInt)
            for_each(IntActs{}, [&]<class A>() { ks[n++] = { isa, W::id, A::id, need, "amx-i8", &gemm_amx_i8<W, A> }; });
        ks[n++] = { isa, W::id, T_BF16, need, "amx-bf16", &gemm_amx_bf16<W> };
    });

    return n;
}

}
