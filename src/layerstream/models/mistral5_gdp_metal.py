"""Fused Apple Silicon Metal kernels (`mx.fast.metal_kernel`) for Mistral 5 `Mistral5GDP`.

Exploits the exact row-wise decoupling of `(b, h, r)` across all `r in 0..dv-1` in both
forward and reverse-time adjoint backward for the `U`-Householder Gated Delta Product recurrence:
  1. **Forward (`gdp_fwd`)**: Each 32-lane Apple Silicon SIMD group owns `2` rows `(r0, r1)` in
     registers (`GdpVec<dk/32>`, e.g. `float4` for `dk=128`), streaming `t = 0 .. S-1` with `0 B`
     threadgroup SRAM, `0` barriers, `pso_max_threads_per_tg = 1024`, and saving compact boundary
     states every `CHK = 64` tokens (`192 MiB` at `S = 16,384`).
  2. **Backward Pass 1 (`gdp_bwd_p1`)**: Exploits the affine state transition Jacobian
     `dS_{t+1}/dS_t = d_t prod_u (I - beta_{t,u} k_{t,u} k_{t,u}^T)` (100% independent of forward
     states `s` and values `v`!) to walk `t = S-1 .. 0` in registers with `0 B` threadgroup SRAM,
     emitting `dv`, `d_initial_state`, and segment-boundary cotangents `ds_seg_end` (`[num_chk, B, H, dv, dk]`).
  3. **Backward Pass 2 (`gdp_bwd_p2`)**: Launches `[num_chk, B * H, 1]` (`6,144` fully parallel
     threadgroups at `S = 16,384`), owning all `dv` rows of `(seg, b, h)` inside one threadgroup
     (`<= 6,224 B` SoA threadgroup SRAM `<= 8,192 B` -> 4 TGs/core on `Apple8`, `0 B` private stack
     spill) to reduce `dq`, `dk`, `d_log_decay`, and `d_beta` across `r` with zero atomics and
     zero `[R_TILES, ...]` memory expansion.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import mlx.core as mx

from layerstream.models.mistral5_mlx import _gdp_chunked_inner, gdp_chunked_recurrence

GDP_METAL_CHK: int = 64

_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <uint V>
struct GdpVec;

template <>
struct GdpVec<1u> {
    float v;
    static inline GdpVec zero() { return {0.0f}; }
    static inline GdpVec load(device const float* p) { return {*p}; }
    static inline GdpVec load(constant const float* p) { return {*p}; }
    static inline void store(device float* p, GdpVec x) { *p = x.v; }
    static inline GdpVec scale(float a, GdpVec x) { return {a * x.v}; }
    static inline GdpVec add(GdpVec a, GdpVec b) { return {a.v + b.v}; }
    static inline GdpVec fma_s(float s, GdpVec k, GdpVec st) {
        return {metal::fma(s, k.v, st.v)};
    }
    static inline GdpVec dk_term(GdpVec ds, float del, float de, GdpVec s) {
        return {metal::fma(del, ds.v, -(de * s.v))};
    }
    static inline float dot(GdpVec a, GdpVec b) { return a.v * b.v; }
    inline float comp(uint idx) const { (void)idx; return v; }
    inline void set_comp(uint idx, float val) { (void)idx; v = val; }
};

template <>
struct GdpVec<2u> {
    float2 v;
    static inline GdpVec zero() { return {float2(0.0f)}; }
    static inline GdpVec load(device const float* p) {
        return {float2(*reinterpret_cast<device const packed_float2*>(p))};
    }
    static inline GdpVec load(constant const float* p) {
        return {float2(*reinterpret_cast<constant const packed_float2*>(p))};
    }
    static inline void store(device float* p, GdpVec x) {
        *reinterpret_cast<device float2*>(p) = x.v;
    }
    static inline GdpVec scale(float a, GdpVec x) { return {a * x.v}; }
    static inline GdpVec add(GdpVec a, GdpVec b) { return {a.v + b.v}; }
    static inline GdpVec fma_s(float s, GdpVec k, GdpVec st) {
        return {float2(
            metal::fma(s, k.v.x, st.v.x),
            metal::fma(s, k.v.y, st.v.y)
        )};
    }
    static inline GdpVec dk_term(GdpVec ds, float del, float de, GdpVec s) {
        float2 neg = -(de * s.v);
        return fma_s(del, ds, {neg});
    }
    static inline float dot(GdpVec a, GdpVec b) {
        return metal::fma(a.v.x, b.v.x, a.v.y * b.v.y);
    }
    inline float comp(uint idx) const { return (idx == 0u) ? v.x : v.y; }
    inline void set_comp(uint idx, float val) {
        if (idx == 0u) v.x = val;
        else v.y = val;
    }
};

template <>
struct GdpVec<4u> {
    float4 v;
    static inline GdpVec zero() { return {float4(0.0f)}; }
    static inline GdpVec load(device const float* p) {
        return {float4(*reinterpret_cast<device const packed_float4*>(p))};
    }
    static inline GdpVec load(constant const float* p) {
        return {float4(*reinterpret_cast<constant const packed_float4*>(p))};
    }
    static inline void store(device float* p, GdpVec x) {
        *reinterpret_cast<device float4*>(p) = x.v;
    }
    static inline GdpVec scale(float a, GdpVec x) { return {a * x.v}; }
    static inline GdpVec add(GdpVec a, GdpVec b) { return {a.v + b.v}; }
    static inline GdpVec fma_s(float s, GdpVec k, GdpVec st) {
        return {float4(
            metal::fma(s, k.v.x, st.v.x),
            metal::fma(s, k.v.y, st.v.y),
            metal::fma(s, k.v.z, st.v.z),
            metal::fma(s, k.v.w, st.v.w)
        )};
    }
    static inline GdpVec dk_term(GdpVec ds, float del, float de, GdpVec s) {
        float4 neg = -(de * s.v);
        return fma_s(del, ds, {neg});
    }
    static inline float dot(GdpVec a, GdpVec b) {
        float p01 = metal::fma(a.v.x, b.v.x, a.v.y * b.v.y);
        float p23 = metal::fma(a.v.z, b.v.z, a.v.w * b.v.w);
        return p01 + p23;
    }
    inline float comp(uint idx) const {
        return (idx < 2u) ? ((idx == 0u) ? v.x : v.y) : ((idx == 2u) ? v.z : v.w);
    }
    inline void set_comp(uint idx, float val) {
        if (idx == 0u) v.x = val;
        else if (idx == 1u) v.y = val;
        else if (idx == 2u) v.z = val;
        else v.w = val;
    }
};

template <uint V>
inline GdpVec<V> gdp_select4_vec(uint idx, GdpVec<V> a0, GdpVec<V> a1, GdpVec<V> a2, GdpVec<V> a3) {
    return (idx < 2u) ? ((idx == 0u) ? a0 : a1) : ((idx == 2u) ? a2 : a3);
}

template <uint K_DK, uint K_VEC, uint K_U, typename KPtr, typename VPtr, typename GPtr, typename BPtr>
inline GdpVec<K_VEC> gdp_advance_tok(
    GdpVec<K_VEC> s,
    uint b, uint t, uint h, uint r,
    uint S, uint H, uint DV, uint c0,
    KPtr k, VPtr v, GPtr log_decay, BPtr beta
) {
    using Vec = GdpVec<K_VEC>;
    const size_t bth = (size_t(b) * S + t) * H + h;
    s = Vec::scale(metal::exp(log_decay[bth]), s);
    const size_t k_base = bth * K_U * K_DK + c0;
    const size_t v_base = bth * K_U * DV + r;
    const size_t b_base = bth * K_U;
    #pragma unroll
    for (uint u = 0u; u < K_U; ++u) {
        const Vec kv = Vec::load(k + k_base + u * K_DK);
        const float proj = simd_sum(Vec::dot(s, kv));
        const float delta = beta[b_base + u] * (v[v_base + u * DV] - proj);
        s = Vec::fma_s(delta, kv, s);
    }
    return s;
}
"""

# Forward kernel body: metal-xray pick winner `v2_tg4_r2` (128 threads/TG = 4 SGs, 2 rows/SG, 0 B SRAM, 1024 max threads/TG).
_FWD_SRC = r"""
    constexpr uint K_DK = uint(T_DK);
    constexpr uint K_VEC = uint(T_VEC);
    constexpr uint K_U = uint(T_U);
    constexpr uint CHK = 64u;
    using Vec = GdpVec<K_VEC>;

    const uint B = params[0];
    const uint S = params[1];
    const uint H = params[2];
    const uint DV = params[3];
    const uint has_init = params[4];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r0 = (threadgroup_position_in_grid.x * 4u + sg) * 2u;
    const uint r1 = r0 + 1u;
    const uint bh = threadgroup_position_in_grid.y;
    if (r0 >= DV || bh >= B * H) return;
    const bool has_r1 = (r1 < DV);
    const uint b = bh / H;
    const uint h = bh % H;
    const uint c0 = lane * K_VEC;

    const size_t st_off0 = ((size_t(b) * H + h) * DV + r0) * K_DK + c0;
    const size_t st_off1 = st_off0 + K_DK;
    const size_t bh_st_stride = size_t(B) * H * DV * K_DK;

    Vec s0 = (has_init != 0u) ? Vec::load(init_state + st_off0) : Vec::zero();
    Vec s1 = (has_init != 0u && has_r1) ? Vec::load(init_state + st_off1) : Vec::zero();

    for (uint t = 0u; t < S; ++t) {
        if ((t & (CHK - 1u)) == 0u) {
            const size_t chk_base = size_t(t / CHK) * bh_st_stride;
            Vec::store(saved_st + chk_base + st_off0, s0);
            if (has_r1) {
                Vec::store(saved_st + chk_base + st_off1, s1);
            }
        }

        const size_t bth = (size_t(b) * S + t) * H + h;
        const float dec = metal::exp(log_decay[bth]);
        s0 = Vec::scale(dec, s0);
        s1 = Vec::scale(dec, s1);

        const size_t k_base = bth * K_U * K_DK + c0;
        const size_t v_base = bth * K_U * DV;
        const size_t b_base = bth * K_U;

        #pragma unroll
        for (uint u = 0u; u < K_U; ++u) {
            const Vec kv = Vec::load(k + k_base + u * K_DK);
            const float bu = beta[b_base + u];
            const size_t vu_off = v_base + u * DV;

            const float proj0 = simd_sum(Vec::dot(s0, kv));
            const float delta0 = bu * (v[vu_off + r0] - proj0);
            s0 = Vec::fma_s(delta0, kv, s0);

            if (has_r1) {
                const float proj1 = simd_sum(Vec::dot(s1, kv));
                const float delta1 = bu * (v[vu_off + r1] - proj1);
                s1 = Vec::fma_s(delta1, kv, s1);
            }
        }

        const Vec qv = Vec::load(q + bth * K_DK + c0);
        const float yt0 = simd_sum(Vec::dot(s0, qv));
        const float yt1 = has_r1 ? simd_sum(Vec::dot(s1, qv)) : 0.0f;
        if (lane == 0u) {
            const size_t y_off = bth * DV;
            y[y_off + r0] = yt0;
            if (has_r1) {
                y[y_off + r1] = yt1;
            }
        }
    }

    Vec::store(final_st + st_off0, s0);
    if (has_r1) {
        Vec::store(final_st + st_off1, s1);
    }
"""

# Backward Pass 1 body: metal-xray pick winner `v2_tg4_r2` (reverse-time ds propagation + dv output + segment boundary cotangents).
_BWD_P1_SRC = r"""
    constexpr uint K_DK = uint(T_DK);
    constexpr uint K_VEC = uint(T_VEC);
    constexpr uint K_U = uint(T_U);
    constexpr uint CHK = 64u;
    using Vec = GdpVec<K_VEC>;

    const uint B = params[0];
    const uint S = params[1];
    const uint H = params[2];
    const uint DV = params[3];
    const uint has_dfinal = params[4];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r0 = (threadgroup_position_in_grid.x * 4u + sg) * 2u;
    const uint r1 = r0 + 1u;
    const uint bh = threadgroup_position_in_grid.y;
    if (r0 >= DV || bh >= B * H) return;
    const bool has_r1 = (r1 < DV);
    const uint b = bh / H;
    const uint h = bh % H;
    const uint c0 = lane * K_VEC;

    const size_t st_off0 = ((size_t(b) * H + h) * DV + r0) * K_DK + c0;
    const size_t st_off1 = st_off0 + K_DK;
    const size_t bh_st_stride = size_t(B) * H * DV * K_DK;

    Vec ds0 = (has_dfinal != 0u) ? Vec::load(d_final_st + st_off0) : Vec::zero();
    Vec ds1 = (has_dfinal != 0u && has_r1) ? Vec::load(d_final_st + st_off1) : Vec::zero();

    uint t = S;
    while (t > 0u) {
        --t;
        if (t == S - 1u || ((t + 1u) & (CHK - 1u)) == 0u) {
            const size_t chk_base = size_t(t / CHK) * bh_st_stride;
            Vec::store(ds_seg_end + chk_base + st_off0, ds0);
            if (has_r1) {
                Vec::store(ds_seg_end + chk_base + st_off1, ds1);
            }
        }

        const size_t bth = (size_t(b) * S + t) * H + h;
        const Vec qv = Vec::load(q + bth * K_DK + c0);
        const size_t dy_base = bth * DV;
        ds0 = Vec::fma_s(dy[dy_base + r0], qv, ds0);
        if (has_r1) {
            ds1 = Vec::fma_s(dy[dy_base + r1], qv, ds1);
        }

        const size_t k_base = bth * K_U * K_DK + c0;
        const size_t v_base = bth * K_U * DV;
        const size_t b_base = bth * K_U;

        #pragma unroll
        for (int u = int(K_U) - 1; u >= 0; --u) {
            const uint uu = uint(u);
            const Vec kv = Vec::load(k + k_base + uu * K_DK);
            const float bu = beta[b_base + uu];
            const size_t vu_off = v_base + uu * DV;

            const float de0 = bu * simd_sum(Vec::dot(ds0, kv));
            ds0 = Vec::fma_s(-de0, kv, ds0);
            float de1 = 0.0f;
            if (has_r1) {
                de1 = bu * simd_sum(Vec::dot(ds1, kv));
                ds1 = Vec::fma_s(-de1, kv, ds1);
            }
            if (lane == 0u) {
                dv_out[vu_off + r0] = de0;
                if (has_r1) {
                    dv_out[vu_off + r1] = de1;
                }
            }
        }

        const float dec = metal::exp(log_decay[bth]);
        ds0 = Vec::scale(dec, ds0);
        ds1 = Vec::scale(dec, ds1);
    }

    Vec::store(d_init_st + st_off0, ds0);
    if (has_r1) {
        Vec::store(d_init_st + st_off1, ds1);
    }
"""

# Backward Pass 2 body: metal-xray pick winner `v2_4sg_1bar` (100% segment-parallel [num_chk, B*H, 1],
# 4 simdgroups/TG = 128 threads/TG, <= 6,224 B SoA TG SRAM <= 8,192 B -> 4 TGs/core, only 2 barriers/token,
# tg_scal4 strictly enclosed between barriers across all K_U in 1..4, 0 B private stack spill, 0 atomics).
_BWD_P2_SRC = r"""
    constexpr uint K_DK = uint(T_DK);
    constexpr uint K_VEC = uint(T_VEC);
    constexpr uint K_U = uint(T_U);
    constexpr uint CHK = 64u;
    constexpr uint FIRST_SLOTS = (1u + K_U < 4u) ? (1u + K_U) : 4u;
    using Vec = GdpVec<K_VEC>;

    threadgroup float tg_vec4[4][3][K_VEC][32];
    threadgroup float tg_scal4[5][4];

    const uint B = params[0];
    const uint S = params[1];
    const uint H = params[2];
    const uint DV = params[3];

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint seg = threadgroup_position_in_grid.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint t0 = seg * CHK;
    if (t0 >= S || bh >= B * H) return;
    const uint seg_len = min(CHK, S - t0);
    const uint b = bh / H;
    const uint h = bh % H;
    const uint c0 = lane * K_VEC;
    const size_t bh_st_stride = size_t(B) * H * DV * K_DK;
    const uint num_groups = DV >> 2;

    for (uint g = 0u; g < num_groups; ++g) {
        const uint r = (g << 2) + sg;
        const size_t st_off = size_t(seg) * bh_st_stride + ((size_t(b) * H + h) * DV + r) * K_DK + c0;
        const Vec s_init = Vec::load(saved_st + st_off);
        Vec ds = Vec::load(ds_seg_end + st_off);

        const uint num_sub = (seg_len + 15u) >> 4;
        Vec s = s_init;
        Vec sub1 = Vec::zero(), sub2 = Vec::zero(), sub3 = Vec::zero();
        for (uint sw = 0u; sw + 1u < num_sub; ++sw) {
            const uint base_t = t0 + (sw << 4);
            for (uint step = 0u; step < 16u; ++step) {
                s = gdp_advance_tok<K_DK, K_VEC, K_U>(s, b, base_t + step, h, r, S, H, DV, c0, k, v, log_decay, beta);
            }
            if (sw == 0u) sub1 = s;
            else if (sw == 1u) sub2 = s;
            else sub3 = s;
        }

        uint sw = num_sub;
        while (sw > 0u) {
            --sw;
            const uint sw_start = sw << 4;
            const uint sw_len = min(16u, seg_len - sw_start);
            const uint num_mini = (sw_len + 3u) >> 2;
            s = gdp_select4_vec<K_VEC>(sw, s_init, sub1, sub2, sub3);
            const Vec mini0 = s;
            Vec mini1 = Vec::zero(), mini2 = Vec::zero(), mini3 = Vec::zero();
            for (uint mw = 0u; mw + 1u < num_mini; ++mw) {
                const uint base_t = t0 + sw_start + (mw << 2);
                for (uint step = 0u; step < 4u; ++step) {
                    s = gdp_advance_tok<K_DK, K_VEC, K_U>(s, b, base_t + step, h, r, S, H, DV, c0, k, v, log_decay, beta);
                }
                if (mw == 0u) mini1 = s;
                else if (mw == 1u) mini2 = s;
                else mini3 = s;
            }

            uint mw = num_mini;
            while (mw > 0u) {
                --mw;
                const uint mw_start = sw_start + (mw << 2);
                const uint mw_len = min(4u, seg_len - mw_start);
                const Vec tok0 = gdp_select4_vec<K_VEC>(mw, mini0, mini1, mini2, mini3);
                Vec tok1 = Vec::zero(), tok2 = Vec::zero(), tok3 = Vec::zero();
                if (mw_len > 1u) {
                    tok1 = gdp_advance_tok<K_DK, K_VEC, K_U>(tok0, b, t0 + mw_start + 0u, h, r, S, H, DV, c0, k, v, log_decay, beta);
                }
                if (mw_len > 2u) {
                    tok2 = gdp_advance_tok<K_DK, K_VEC, K_U>(tok1, b, t0 + mw_start + 1u, h, r, S, H, DV, c0, k, v, log_decay, beta);
                }
                if (mw_len > 3u) {
                    tok3 = gdp_advance_tok<K_DK, K_VEC, K_U>(tok2, b, t0 + mw_start + 2u, h, r, S, H, DV, c0, k, v, log_decay, beta);
                }

                uint tw = mw_len;
                while (tw > 0u) {
                    --tw;
                    const uint t = t0 + mw_start + tw;
                    const size_t bth = (size_t(b) * S + t) * H + h;
                    const float dec = metal::exp(log_decay[bth]);

                    Vec s_u[K_U + 1u];
                    float e_u[K_U];
                    float delta_u[K_U];
                    Vec kv_u[K_U];
                    float b_u[K_U];

                    s_u[0] = Vec::scale(dec, gdp_select4_vec<K_VEC>(tw, tok0, tok1, tok2, tok3));
                    const size_t k_base = bth * K_U * K_DK + c0;
                    const size_t v_base = bth * K_U * DV + r;
                    const size_t b_base = bth * K_U;

                    #pragma unroll
                    for (uint u = 0u; u < K_U; ++u) {
                        kv_u[u] = Vec::load(k + k_base + u * K_DK);
                        b_u[u] = beta[b_base + u];
                        const float proj = simd_sum(Vec::dot(s_u[u], kv_u[u]));
                        e_u[u] = v[v_base + u * DV] - proj;
                        delta_u[u] = b_u[u] * e_u[u];
                        s_u[u + 1u] = Vec::fma_s(delta_u[u], kv_u[u], s_u[u]);
                    }

                    const float dyt = dy[bth * DV + r];
                    const Vec dq_c = Vec::scale(dyt, s_u[K_U]);
                    ds = Vec::fma_s(dyt, Vec::load(q + bth * K_DK + c0), ds);

                    Vec dk_c[K_U];
                    float db_c[K_U];
                    #pragma unroll
                    for (int u = int(K_U) - 1; u >= 0; --u) {
                        const uint uu = uint(u);
                        const float ddelta = simd_sum(Vec::dot(ds, kv_u[uu]));
                        const float de = b_u[uu] * ddelta;
                        db_c[uu] = ddelta * e_u[uu];
                        dk_c[uu] = Vec::dk_term(ds, delta_u[uu], de, s_u[uu]);
                        ds = Vec::fma_s(-de, kv_u[uu], ds);
                    }

                    const float dg_c = simd_sum(Vec::dot(ds, s_u[0]));
                    ds = Vec::scale(dec, ds);

                    // Write up to 4 vectors (dq, dk0, dk1, dk2) + scalars into SoA TG SRAM in 1 barrier!
                    if (sg != 0u) {
                        const uint ki = sg - 1u;
                        #pragma unroll
                        for (uint c = 0u; c < K_VEC; ++c) {
                            tg_vec4[0][ki][c][lane] = dq_c.comp(c);
                        }
                    }
                    #pragma unroll
                    for (uint slot = 1u; slot < FIRST_SLOTS; ++slot) {
                        if (sg != slot) {
                            const uint ki = (sg < slot) ? sg : (sg - 1u);
                            #pragma unroll
                            for (uint c = 0u; c < K_VEC; ++c) {
                                tg_vec4[slot][ki][c][lane] = dk_c[slot - 1u].comp(c);
                            }
                        }
                    }
                    if (lane == 0u) {
                        tg_scal4[0][sg] = dg_c;
                        #pragma unroll
                        for (uint u = 0u; u < K_U; ++u) {
                            tg_scal4[1u + u][sg] = db_c[u];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sg < FIRST_SLOTS) {
                        #pragma clang fp reassociate(off) contract(off)
                        const Vec my_v = (sg == 0u) ? dq_c : dk_c[sg - 1u];
                        device float* dst_ptr = (sg == 0u)
                            ? (dq_out + bth * K_DK + c0)
                            : (dk_out + k_base + (sg - 1u) * K_DK);
                        Vec o0, o1, o2;
                        #pragma unroll
                        for (uint c = 0u; c < K_VEC; ++c) {
                            o0.set_comp(c, tg_vec4[sg][0][c][lane]);
                            o1.set_comp(c, tg_vec4[sg][1][c][lane]);
                            o2.set_comp(c, tg_vec4[sg][2][c][lane]);
                        }
                        const Vec v0 = (sg == 0u) ? my_v : o0;
                        const Vec v1 = (sg == 0u) ? o0 : ((sg == 1u) ? my_v : o1);
                        const Vec v2 = (sg < 2u) ? o1 : ((sg == 2u) ? my_v : o2);
                        const Vec v3 = (sg == 3u) ? my_v : o2;

                        Vec acc = (g == 0u) ? v0 : Vec::add(Vec::load(dst_ptr), v0);
                        acc = Vec::add(acc, v1);
                        acc = Vec::add(acc, v2);
                        acc = Vec::add(acc, v3);
                        Vec::store(dst_ptr, acc);
                    }
                    if (sg == 0u && lane < (1u + K_U)) {
                        #pragma clang fp reassociate(off) contract(off)
                        device float* s_dst = (lane == 0u) ? (dg_out + bth) : (db_out + b_base + (lane - 1u));
                        float s_acc = (g == 0u) ? tg_scal4[lane][0] : (*s_dst + tg_scal4[lane][0]);
                        s_acc = s_acc + tg_scal4[lane][1];
                        s_acc = s_acc + tg_scal4[lane][2];
                        s_acc = s_acc + tg_scal4[lane][3];
                        *s_dst = s_acc;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    // Extra slot for K_U == 4u (dk_c[3])
                    if (K_U == 4u) {
                        const Vec dk3 = dk_c[K_U - 1u];
                        if (sg != 0u) {
                            const uint ki = sg - 1u;
                            #pragma unroll
                            for (uint c = 0u; c < K_VEC; ++c) {
                                tg_vec4[0][ki][c][lane] = dk3.comp(c);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg == 0u) {
                            #pragma clang fp reassociate(off) contract(off)
                            device float* dst3 = dk_out + k_base + 3u * K_DK;
                            Vec o0, o1, o2;
                            #pragma unroll
                            for (uint c = 0u; c < K_VEC; ++c) {
                                o0.set_comp(c, tg_vec4[0][0][c][lane]);
                                o1.set_comp(c, tg_vec4[0][1][c][lane]);
                                o2.set_comp(c, tg_vec4[0][2][c][lane]);
                            }
                            Vec acc = (g == 0u) ? dk3 : Vec::add(Vec::load(dst3), dk3);
                            acc = Vec::add(acc, o0);
                            acc = Vec::add(acc, o1);
                            acc = Vec::add(acc, o2);
                            Vec::store(dst3, acc);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }
"""

_FWD_KERNEL: Any = None
_BWD_P1_KERNEL: Any = None
_BWD_P2_KERNEL: Any = None


def _get_fwd_kernel() -> Any:
    global _FWD_KERNEL
    if _FWD_KERNEL is None:
        _FWD_KERNEL = mx.fast.metal_kernel(
            name="mistral5_gdp_fwd_r2",
            input_names=["q", "k", "v", "log_decay", "beta", "init_state", "params"],
            output_names=["y", "saved_st", "final_st"],
            header=_METAL_HEADER,
            source=_FWD_SRC,
            ensure_row_contiguous=True,
        )
    return _FWD_KERNEL


def _get_bwd_p1_kernel() -> Any:
    global _BWD_P1_KERNEL
    if _BWD_P1_KERNEL is None:
        _BWD_P1_KERNEL = mx.fast.metal_kernel(
            name="mistral5_gdp_bwd_p1_r2",
            input_names=["q", "k", "log_decay", "beta", "dy", "d_final_st", "params"],
            output_names=["dv_out", "ds_seg_end", "d_init_st"],
            header=_METAL_HEADER,
            source=_BWD_P1_SRC,
            ensure_row_contiguous=True,
        )
    return _BWD_P1_KERNEL


def _get_bwd_p2_kernel() -> Any:
    global _BWD_P2_KERNEL
    if _BWD_P2_KERNEL is None:
        _BWD_P2_KERNEL = mx.fast.metal_kernel(
            name="mistral5_gdp_bwd_p2_4sg_1bar",
            input_names=[
                "q",
                "k",
                "v",
                "log_decay",
                "beta",
                "dy",
                "saved_st",
                "ds_seg_end",
                "params",
            ],
            output_names=["dq_out", "dk_out", "dg_out", "db_out"],
            header=_METAL_HEADER,
            source=_BWD_P2_SRC,
            ensure_row_contiguous=True,
        )
    return _BWD_P2_KERNEL


def _validate_gdp_inputs(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 5 or v.ndim != 5 or log_decay.ndim != 3 or beta.ndim != 4:
        raise ValueError(
            "Expected GDP ranks q=4, k=5, v=5, log_decay=3, beta=4; "
            f"got ({q.ndim}, {k.ndim}, {v.ndim}, {log_decay.ndim}, {beta.ndim})"
        )
    if not all(mx.issubdtype(t.dtype, mx.floating) for t in (q, k, v, log_decay, beta)):
        raise ValueError("All GDP recurrence inputs (q, k, v, log_decay, beta) must have floating dtype")
    bsz, seq_len, heads, num_u, dk = (int(d) for d in k.shape)
    dv = int(v.shape[-1])
    if bsz <= 0 or seq_len < 0 or heads <= 0 or num_u <= 0 or dk <= 0 or dv <= 0:
        raise ValueError(f"Invalid GDP tensor dimensions: k={k.shape}, v={v.shape}")
    if tuple(int(d) for d in q.shape) != (bsz, seq_len, heads, dk):
        raise ValueError(f"q shape {q.shape} does not match expected {(bsz, seq_len, heads, dk)}")
    if tuple(int(d) for d in v.shape) != (bsz, seq_len, heads, num_u, dv):
        raise ValueError(f"v shape {v.shape} does not match expected {(bsz, seq_len, heads, num_u, dv)}")
    if tuple(int(d) for d in log_decay.shape) != (bsz, seq_len, heads):
        raise ValueError(
            f"log_decay shape {log_decay.shape} does not match expected {(bsz, seq_len, heads)}"
        )
    if tuple(int(d) for d in beta.shape) != (bsz, seq_len, heads, num_u):
        raise ValueError(
            f"beta shape {beta.shape} does not match expected {(bsz, seq_len, heads, num_u)}"
        )
    if initial_state is not None:
        if initial_state.ndim != 4 or not mx.issubdtype(initial_state.dtype, mx.floating):
            raise ValueError(
                f"initial_state must be a rank-4 floating tensor, got shape={initial_state.shape}, dtype={initial_state.dtype}"
            )
        if tuple(int(d) for d in initial_state.shape) != (bsz, heads, dv, dk):
            raise ValueError(
                f"initial_state shape {initial_state.shape} does not match expected {(bsz, heads, dv, dk)}"
            )
    return bsz, seq_len, heads, num_u, dk, dv


def _validate_cotangents(
    dy: mx.array,
    d_final: mx.array | None,
    bsz: int,
    seq_len: int,
    heads: int,
    dv: int,
    dk: int,
) -> None:
    if dy.ndim != 4 or not mx.issubdtype(dy.dtype, mx.floating):
        raise ValueError(f"dy must be a rank-4 floating tensor, got shape={dy.shape}, dtype={dy.dtype}")
    if tuple(int(d) for d in dy.shape) != (bsz, seq_len, heads, dv):
        raise ValueError(f"dy shape {dy.shape} does not match expected {(bsz, seq_len, heads, dv)}")
    if d_final is not None:
        if d_final.ndim != 4 or not mx.issubdtype(d_final.dtype, mx.floating):
            raise ValueError(
                f"d_final_state must be a rank-4 floating tensor, got shape={d_final.shape}, dtype={d_final.dtype}"
            )
        if tuple(int(d) for d in d_final.shape) != (bsz, heads, dv, dk):
            raise ValueError(
                f"d_final_state shape {d_final.shape} does not match expected {(bsz, heads, dv, dk)}"
            )


def can_use_gdp_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
) -> bool:
    """Return True when the fused Metal GDP recurrence kernels support these inputs."""
    if os.environ.get("LAYERSTREAM_FAST_GDP", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    if not mx.metal.is_available():
        return False
    if q.ndim != 4 or k.ndim != 5 or v.ndim != 5 or log_decay.ndim != 3 or beta.ndim != 4:
        return False
    if not all(mx.issubdtype(t.dtype, mx.floating) for t in (q, k, v, log_decay, beta)):
        return False
    bsz, seq_len, heads, num_u, dk = (int(d) for d in k.shape)
    dv = int(v.shape[-1])
    if bsz <= 0 or seq_len <= 0 or heads <= 0:
        return False
    if tuple(int(d) for d in q.shape) != (bsz, seq_len, heads, dk):
        return False
    if tuple(int(d) for d in v.shape) != (bsz, seq_len, heads, num_u, dv):
        return False
    if tuple(int(d) for d in log_decay.shape) != (bsz, seq_len, heads):
        return False
    if tuple(int(d) for d in beta.shape) != (bsz, seq_len, heads, num_u):
        return False
    if initial_state is not None:
        if initial_state.ndim != 4 or not mx.issubdtype(initial_state.dtype, mx.floating):
            return False
        if tuple(int(d) for d in initial_state.shape) != (bsz, heads, dv, dk):
            return False
    if dk not in (32, 64, 128):
        return False
    if dv <= 0 or (dv % 8) != 0:
        return False
    return num_u in (1, 2, 3, 4)


def _run_metal_fwd(
    q_f: mx.array,
    k_f: mx.array,
    v_f: mx.array,
    g_f: mx.array,
    b_f: mx.array,
    init_state_f: mx.array | None,
) -> tuple[mx.array, mx.array, mx.array]:
    bsz, seq_len, heads, num_u, dk, dv = _validate_gdp_inputs(
        q_f, k_f, v_f, g_f, b_f, init_state_f
    )
    num_chk = (seq_len + GDP_METAL_CHK - 1) // GDP_METAL_CHK
    has_init = 1 if init_state_f is not None else 0
    init_buf = init_state_f if init_state_f is not None else mx.zeros((1,), dtype=mx.float32)
    params = mx.array([bsz, seq_len, heads, dv, has_init], dtype=mx.uint32)

    r_tgs = (dv + 7) // 8
    y_out, saved_st, final_st = _get_fwd_kernel()(
        inputs=[q_f, k_f, v_f, g_f, b_f, init_buf, params],
        template=[("T_DK", dk), ("T_VEC", dk // 32), ("T_U", num_u)],
        grid=(r_tgs * 128, bsz * heads, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (bsz, seq_len, heads, dv),
            (num_chk, bsz, heads, dv, dk),
            (bsz, heads, dv, dk),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        stream=mx.gpu,
    )
    return y_out, saved_st, final_st


def _run_metal_bwd(
    q_f: mx.array,
    k_f: mx.array,
    v_f: mx.array,
    g_f: mx.array,
    b_f: mx.array,
    saved_st: mx.array,
    dy_f: mx.array,
    d_final_f: mx.array | None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    bsz, seq_len, heads, num_u, dk, dv = _validate_gdp_inputs(q_f, k_f, v_f, g_f, b_f)
    _validate_cotangents(dy_f, d_final_f, bsz, seq_len, heads, dv, dk)
    num_chk = (seq_len + GDP_METAL_CHK - 1) // GDP_METAL_CHK
    if saved_st.ndim != 5 or tuple(int(d) for d in saved_st.shape) != (num_chk, bsz, heads, dv, dk):
        raise ValueError(
            f"saved_st shape {saved_st.shape} does not match expected {(num_chk, bsz, heads, dv, dk)}"
        )
    has_dfinal = 1 if d_final_f is not None else 0
    dfinal_buf = d_final_f if d_final_f is not None else mx.zeros((1,), dtype=mx.float32)

    p1_params = mx.array([bsz, seq_len, heads, dv, has_dfinal], dtype=mx.uint32)
    r_tgs = (dv + 7) // 8
    dv_out, ds_seg_end, d_init_st = _get_bwd_p1_kernel()(
        inputs=[q_f, k_f, g_f, b_f, dy_f, dfinal_buf, p1_params],
        template=[("T_DK", dk), ("T_VEC", dk // 32), ("T_U", num_u)],
        grid=(r_tgs * 128, bsz * heads, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (bsz, seq_len, heads, num_u, dv),
            (num_chk, bsz, heads, dv, dk),
            (bsz, heads, dv, dk),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
        stream=mx.gpu,
    )

    p2_params = mx.array([bsz, seq_len, heads, dv], dtype=mx.uint32)
    dq_out, dk_out, dg_out, db_out = _get_bwd_p2_kernel()(
        inputs=[q_f, k_f, v_f, g_f, b_f, dy_f, saved_st, ds_seg_end, p2_params],
        template=[("T_DK", dk), ("T_VEC", dk // 32), ("T_U", num_u)],
        grid=(num_chk * 128, bsz * heads, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (bsz, seq_len, heads, dk),
            (bsz, seq_len, heads, num_u, dk),
            (bsz, seq_len, heads),
            (bsz, seq_len, heads, num_u),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        stream=mx.gpu,
    )
    return dq_out, dk_out, dv_out, dg_out, db_out, d_init_st


def gdp_metal_fwd_with_tape(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
) -> tuple[
    mx.array,
    mx.array,
    Callable[[mx.array], tuple[mx.array, mx.array, mx.array, mx.array, mx.array]],
]:
    """Run forward GDP recurrence and return `(y_all, final_state, bwd_fn)`.

    `bwd_fn(dy)` computes `(dq, dk, dv, d_log_decay, d_beta)` directly from the
    compact `64`-token forward boundary tape without re-running the forward pass,
    and pops/releases the saved tape upon completion.
    Falls back cleanly to macro-segmented `_gdp_chunked_inner` when Metal fast-path
    preconditions are not met.
    """
    bsz, seq_len, heads, num_u, dk, dv = _validate_gdp_inputs(
        q, k, v, log_decay, beta, initial_state
    )
    use_metal = can_use_gdp_metal(q, k, v, log_decay, beta, initial_state)

    q_f = mx.stop_gradient(q.astype(mx.float32))
    k_f = mx.stop_gradient(k.astype(mx.float32))
    v_f = mx.stop_gradient(v.astype(mx.float32))
    g_f = mx.stop_gradient(log_decay.astype(mx.float32))
    b_f = mx.stop_gradient(beta.astype(mx.float32))
    st0_f = mx.stop_gradient(initial_state.astype(mx.float32)) if initial_state is not None else None

    if seq_len == 0:
        state0 = st0_f if st0_f is not None else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        y_empty = mx.zeros((bsz, 0, heads, dv), dtype=mx.float32)
        mx.eval(y_empty, state0)
        empty_box: list[Any] = [(q_f.shape, k_f.shape, v_f.shape, g_f.shape, b_f.shape)]
        del q_f, k_f, v_f, g_f, b_f, st0_f

        def _empty_bwd(
            dy: mx.array,
            d_final_state: mx.array | None = None,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
            if not empty_box:
                raise RuntimeError("GDP backward tape has already been consumed")
            _validate_cotangents(dy, d_final_state, bsz, 0, heads, dv, dk)
            q_sh, k_sh, v_sh, g_sh, b_sh = empty_box.pop()
            res_e = (
                mx.zeros(q_sh, dtype=mx.float32),
                mx.zeros(k_sh, dtype=mx.float32),
                mx.zeros(v_sh, dtype=mx.float32),
                mx.zeros(g_sh, dtype=mx.float32),
                mx.zeros(b_sh, dtype=mx.float32),
            )
            mx.eval(*res_e)
            return res_e

        return y_empty, state0, _empty_bwd

    if not use_metal:
        chunk_tokens = max(1, 64 // max(1, num_u))
        seg_tokens = max(chunk_tokens, 16 * chunk_tokens)
        bounds = [(s0, min(seq_len, s0 + seg_tokens)) for s0 in range(0, seq_len, seg_tokens)]
        cur_st = st0_f if st0_f is not None else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        saved_macro_states: list[mx.array] = []
        y_parts: list[mx.array] = []
        for s0, s1 in bounds:
            saved_macro_states.append(cur_st)
            y_s, cur_st = _gdp_chunked_inner(
                q_f[:, s0:s1],
                k_f[:, s0:s1],
                v_f[:, s0:s1],
                g_f[:, s0:s1],
                b_f[:, s0:s1],
                cur_st,
                chunk_tokens,
            )
            y_s = mx.stop_gradient(y_s)
            cur_st = mx.stop_gradient(cur_st)
            mx.eval(y_s, cur_st)
            y_parts.append(y_s)

        y_fb = y_parts[0] if len(y_parts) == 1 else mx.concatenate(y_parts, axis=1)
        final_fb = cur_st
        mx.eval(y_fb, final_fb)
        fb_tape_box: list[Any] = [(q_f, k_f, v_f, g_f, b_f, saved_macro_states)]
        del q_f, k_f, v_f, g_f, b_f, st0_f, y_parts, saved_macro_states

        def _fallback_bwd(
            dy: mx.array,
            d_final_state: mx.array | None = None,
        ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
            if not fb_tape_box:
                raise RuntimeError("GDP backward tape has already been consumed")
            _validate_cotangents(dy, d_final_state, bsz, seq_len, heads, dv, dk)
            q_t, k_t, v_t, g_t, b_t, macro_sts = fb_tape_box.pop()
            dy_f = mx.stop_gradient(dy.astype(mx.float32))
            d_st = (
                mx.stop_gradient(d_final_state.astype(mx.float32))
                if d_final_state is not None
                else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
            )
            n_segs = len(bounds)
            dq_p: list[Any] = [None] * n_segs
            dk_p: list[Any] = [None] * n_segs
            dv_p: list[Any] = [None] * n_segs
            dg_p: list[Any] = [None] * n_segs
            db_p: list[Any] = [None] * n_segs
            for idx in range(n_segs - 1, -1, -1):
                s0, s1 = bounds[idx]
                st_in = macro_sts[idx]
                _, (dqs, dks, dvs, dgs, dbs, d_st_prev) = mx.vjp(
                    lambda qs, ks, vs, gs, bs, sts: _gdp_chunked_inner(
                        qs, ks, vs, gs, bs, sts, chunk_tokens
                    ),
                    [
                        q_t[:, s0:s1],
                        k_t[:, s0:s1],
                        v_t[:, s0:s1],
                        g_t[:, s0:s1],
                        b_t[:, s0:s1],
                        st_in,
                    ],
                    [dy_f[:, s0:s1], d_st],
                )
                mx.eval(dqs, dks, dvs, dgs, dbs, d_st_prev)
                dq_p[idx] = dqs
                dk_p[idx] = dks
                dv_p[idx] = dvs
                dg_p[idx] = dgs
                db_p[idx] = dbs
                d_st = d_st_prev
            macro_sts.clear()
            del q_t, k_t, v_t, g_t, b_t, macro_sts, d_st
            res_fb = (
                dq_p[0] if n_segs == 1 else mx.concatenate(dq_p, axis=1),
                dk_p[0] if n_segs == 1 else mx.concatenate(dk_p, axis=1),
                dv_p[0] if n_segs == 1 else mx.concatenate(dv_p, axis=1),
                dg_p[0] if n_segs == 1 else mx.concatenate(dg_p, axis=1),
                db_p[0] if n_segs == 1 else mx.concatenate(db_p, axis=1),
            )
            mx.eval(*res_fb)
            return res_fb

        return y_fb, final_fb, _fallback_bwd

    y_all, saved_st, final_st = _run_metal_fwd(q_f, k_f, v_f, g_f, b_f, st0_f)
    mx.eval(y_all, saved_st, final_st)
    tape_box: list[Any] = [(q_f, k_f, v_f, g_f, b_f, saved_st)]
    del q_f, k_f, v_f, g_f, b_f, saved_st, st0_f

    def _metal_bwd(
        dy: mx.array,
        d_final_state: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        if not tape_box:
            raise RuntimeError("GDP Metal backward tape has already been consumed")
        _validate_cotangents(dy, d_final_state, bsz, seq_len, heads, dv, dk)
        q_t, k_t, v_t, g_t, b_t, saved_t = tape_box.pop()
        dy_f = mx.stop_gradient(dy.astype(mx.float32))
        dfinal_f = (
            mx.stop_gradient(d_final_state.astype(mx.float32))
            if d_final_state is not None
            else None
        )
        dq_o, dk_o, dv_o, dg_o, db_o, _ = _run_metal_bwd(
            q_t, k_t, v_t, g_t, b_t, saved_t, dy_f, dfinal_f
        )
        del q_t, k_t, v_t, g_t, b_t, saved_t
        mx.eval(dq_o, dk_o, dv_o, dg_o, db_o)
        return dq_o, dk_o, dv_o, dg_o, db_o

    return y_all, final_st, _metal_bwd


@mx.custom_function
def _gdp_metal_custom_no_init(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    y_out, saved_st, final_st = _run_metal_fwd(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        log_decay.astype(mx.float32),
        beta.astype(mx.float32),
        None,
    )
    return y_out, final_st, saved_st


@_gdp_metal_custom_no_init.vjp
def _gdp_metal_custom_no_init_vjp(
    primals: Any,
    cotangents: Any,
    outputs: Any,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    q, k, v, log_decay, beta = primals
    saved_st = outputs[2]
    dy = cotangents[0]
    d_final = cotangents[1]
    dy_f = (
        dy.astype(mx.float32)
        if dy is not None
        else mx.zeros((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=mx.float32)
    )
    d_final_f = d_final.astype(mx.float32) if d_final is not None else None
    dq, dk_o, dv_o, dg_o, db_o, _ = _run_metal_bwd(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        log_decay.astype(mx.float32),
        beta.astype(mx.float32),
        saved_st,
        dy_f,
        d_final_f,
    )
    return (
        dq.astype(q.dtype),
        dk_o.astype(k.dtype),
        dv_o.astype(v.dtype),
        dg_o.astype(log_decay.dtype),
        db_o.astype(beta.dtype),
    )


@mx.custom_function
def _gdp_metal_custom_with_init(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    y_out, saved_st, final_st = _run_metal_fwd(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        log_decay.astype(mx.float32),
        beta.astype(mx.float32),
        initial_state.astype(mx.float32),
    )
    return y_out, final_st, saved_st


@_gdp_metal_custom_with_init.vjp
def _gdp_metal_custom_with_init_vjp(
    primals: Any,
    cotangents: Any,
    outputs: Any,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    q, k, v, log_decay, beta, initial_state = primals
    saved_st = outputs[2]
    dy = cotangents[0]
    d_final = cotangents[1]
    dy_f = (
        dy.astype(mx.float32)
        if dy is not None
        else mx.zeros((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=mx.float32)
    )
    d_final_f = d_final.astype(mx.float32) if d_final is not None else None
    dq, dk_o, dv_o, dg_o, db_o, d_init = _run_metal_bwd(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        log_decay.astype(mx.float32),
        beta.astype(mx.float32),
        saved_st,
        dy_f,
        d_final_f,
    )
    return (
        dq.astype(q.dtype),
        dk_o.astype(k.dtype),
        dv_o.astype(v.dtype),
        dg_o.astype(log_decay.dtype),
        db_o.astype(beta.dtype),
        d_init.astype(initial_state.dtype),
    )


def _fallback_segmented_with_init(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array,
) -> tuple[mx.array, mx.array]:
    bsz, seq_len, heads, num_u, dk = (int(d) for d in k.shape)
    dv = int(v.shape[-1])
    chunk_tokens = max(1, 64 // max(1, num_u))
    seg_tokens = max(chunk_tokens, 16 * chunk_tokens)
    if seq_len <= seg_tokens:
        return _gdp_chunked_inner(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            log_decay.astype(mx.float32),
            beta.astype(mx.float32),
            initial_state.astype(mx.float32),
            chunk_tokens,
        )

    @mx.custom_function
    def _seg_fn(
        qi: mx.array,
        ki: mx.array,
        vi: mx.array,
        gi: mx.array,
        bi: mx.array,
        sti: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        qf = mx.stop_gradient(qi.astype(mx.float32))
        kf = mx.stop_gradient(ki.astype(mx.float32))
        vf = mx.stop_gradient(vi.astype(mx.float32))
        gf = mx.stop_gradient(gi.astype(mx.float32))
        bf = mx.stop_gradient(bi.astype(mx.float32))
        cur = mx.stop_gradient(sti.astype(mx.float32))
        saved: list[mx.array] = []
        yp: list[mx.array] = []
        for s0 in range(0, seq_len, seg_tokens):
            s1 = min(seq_len, s0 + seg_tokens)
            saved.append(cur)
            ys, cur = _gdp_chunked_inner(
                qf[:, s0:s1], kf[:, s0:s1], vf[:, s0:s1], gf[:, s0:s1], bf[:, s0:s1], cur, chunk_tokens
            )
            ys = mx.stop_gradient(ys)
            cur = mx.stop_gradient(cur)
            mx.eval(ys, cur)
            yp.append(ys)
        y_cat = mx.concatenate(yp, axis=1)
        saved_arr = mx.stack(saved, axis=0)
        mx.eval(y_cat, cur, saved_arr)
        return y_cat, cur, saved_arr

    @_seg_fn.vjp
    def _seg_vjp(
        primals: Any,
        cotangents: Any,
        outputs: Any,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        qi, ki, vi, gi, bi, sti = primals
        saved_arr = outputs[2]
        dy_c = cotangents[0]
        df_c = cotangents[1]
        qf = mx.stop_gradient(qi.astype(mx.float32))
        kf = mx.stop_gradient(ki.astype(mx.float32))
        vf = mx.stop_gradient(vi.astype(mx.float32))
        gf = mx.stop_gradient(gi.astype(mx.float32))
        bf = mx.stop_gradient(bi.astype(mx.float32))
        dyf = (
            mx.stop_gradient(dy_c.astype(mx.float32))
            if dy_c is not None
            else mx.zeros((bsz, seq_len, heads, dv), dtype=mx.float32)
        )
        d_st = (
            mx.stop_gradient(df_c.astype(mx.float32))
            if df_c is not None
            else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        )
        bounds = [(s0, min(seq_len, s0 + seg_tokens)) for s0 in range(0, seq_len, seg_tokens)]
        n_segs = len(bounds)
        dqp: list[Any] = [None] * n_segs
        dkp: list[Any] = [None] * n_segs
        dvp: list[Any] = [None] * n_segs
        dgp: list[Any] = [None] * n_segs
        dbp: list[Any] = [None] * n_segs
        for idx in range(n_segs - 1, -1, -1):
            s0, s1 = bounds[idx]
            st_in = mx.stop_gradient(saved_arr[idx])
            _, (dqs, dks, dvs, dgs, dbs, d_st_prev) = mx.vjp(
                lambda qs, ks, vs, gs, bs, sts: _gdp_chunked_inner(
                    qs, ks, vs, gs, bs, sts, chunk_tokens
                ),
                [qf[:, s0:s1], kf[:, s0:s1], vf[:, s0:s1], gf[:, s0:s1], bf[:, s0:s1], st_in],
                [dyf[:, s0:s1], d_st],
            )
            mx.eval(dqs, dks, dvs, dgs, dbs, d_st_prev)
            dqp[idx], dkp[idx], dvp[idx], dgp[idx], dbp[idx] = dqs, dks, dvs, dgs, dbs
            d_st = d_st_prev
        return (
            mx.concatenate(dqp, axis=1).astype(qi.dtype),
            mx.concatenate(dkp, axis=1).astype(ki.dtype),
            mx.concatenate(dvp, axis=1).astype(vi.dtype),
            mx.concatenate(dgp, axis=1).astype(gi.dtype),
            mx.concatenate(dbp, axis=1).astype(bi.dtype),
            d_st.astype(sti.dtype),
        )

    y_o, f_st, _ = _seg_fn(q, k, v, log_decay, beta, initial_state)
    return y_o, f_st


def gdp_metal_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_decay: mx.array,
    beta: mx.array,
    initial_state: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Differentiable Metal-accelerated `U`-Householder GDP recurrence returning `(y, final_state)`.

    Supports `mx.grad`, `mx.value_and_grad`, and `mx.vjp` via `@mx.custom_function` (reusing
    `saved_states` directly from forward outputs with zero forward re-execution), and falls
    back cleanly to macro-segmented `gdp_chunked_recurrence` if `can_use_gdp_metal(...)` is False.
    """
    bsz, seq_len, heads, _, dk, dv = _validate_gdp_inputs(
        q, k, v, log_decay, beta, initial_state
    )
    if seq_len == 0:
        state0 = (
            initial_state.astype(mx.float32)
            if initial_state is not None
            else mx.zeros((bsz, heads, dv, dk), dtype=mx.float32)
        )
        return mx.zeros((bsz, 0, heads, dv), dtype=mx.float32), state0

    if not can_use_gdp_metal(q, k, v, log_decay, beta, initial_state):
        if initial_state is None:
            return gdp_chunked_recurrence(
                q.astype(mx.float32),
                k.astype(mx.float32),
                v.astype(mx.float32),
                log_decay.astype(mx.float32),
                beta.astype(mx.float32),
            )
        return _fallback_segmented_with_init(q, k, v, log_decay, beta, initial_state)

    if initial_state is None:
        y_out, final_st, _ = _gdp_metal_custom_no_init(q, k, v, log_decay, beta)
        return y_out, final_st

    y_out, final_st, _ = _gdp_metal_custom_with_init(q, k, v, log_decay, beta, initial_state)
    return y_out, final_st


__all__ = [
    "GDP_METAL_CHK",
    "can_use_gdp_metal",
    "gdp_metal_fwd_with_tape",
    "gdp_metal_recurrence",
]
