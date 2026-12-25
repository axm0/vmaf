/**
 *
 *  Copyright 2016-2026 Netflix, Inc.
 *
 *     Licensed under the BSD+Patent License (the "License");
 *     you may not use this file except in compliance with the License.
 *     You may obtain a copy of the License at
 *
 *         https://opensource.org/licenses/BSDplusPatent
 *
 *     Unless required by applicable law or agreed to in writing, software
 *     distributed under the License is distributed on an "AS IS" BASIS,
 *     WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *     See the License for the specific language governing permissions and
 *     limitations under the License.
 *
 */

#include <arm_neon.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "adm_neon.h"
#include "feature/common/macros.h"

/* ---- wavelet ---- */

typedef struct DwtTaps { int16x4_t lo, hi; } DwtTaps;

static inline DwtTaps dwt_taps(void)
{
    return (DwtTaps) { vld1_s16(dwt2_db2_coeffs_lo), vld1_s16(dwt2_db2_coeffs_hi) };
}

static inline int32x4_t dwt_mac_lo(const int16x8_t s[4], int16x4_t f)
{
    int32x4_t a = vmull_lane_s16(vget_low_s16(s[0]), f, 0);
    a = vmlal_lane_s16(a, vget_low_s16(s[1]), f, 1);
    a = vmlal_lane_s16(a, vget_low_s16(s[2]), f, 2);
    return vmlal_lane_s16(a, vget_low_s16(s[3]), f, 3);
}

static inline int32x4_t dwt_mac_hi(const int16x8_t s[4], int16x4_t f)
{
    int32x4_t a = vmull_high_lane_s16(s[0], f, 0);
    a = vmlal_high_lane_s16(a, s[1], f, 1);
    a = vmlal_high_lane_s16(a, s[2], f, 2);
    return vmlal_high_lane_s16(a, s[3], f, 3);
}

/* The taps add up to less than 2^16 in magnitude, so four products of 16 bit samples fit in 32 bits. */
static inline int16x8_t dwt_vfilter(const int16x8_t s[4], int16x4_t f, int32x4_t neg_bits)
{
    return vcombine_s16(vmovn_s32(vrshlq_s32(dwt_mac_lo(s, f), neg_bits)),
                        vmovn_s32(vrshlq_s32(dwt_mac_hi(s, f), neg_bits)));
}

static inline int16x8_t dwt_hfilter(const int16x8_t s[4], int16x4_t f)
{
    return vrshrn_high_n_s32(vrshrn_n_s32(dwt_mac_lo(s, f), 16), dwt_mac_hi(s, f), 16);
}

static inline int16x8_t dwt_load(const void *src, size_t off, bool wide, int16x8_t half)
{
    if (wide)
        return vsubq_s16(vreinterpretq_s16_u16(vld1q_u16((const uint16_t *)src + off)), half);
    return vreinterpretq_s16_u16(vsubl_u8(vld1_u8((const uint8_t *)src + off), vdup_n_u8(128)));
}

static inline int32_t dwt_tap4(const int16_t *f, int32_t s0, int32_t s1, int32_t s2, int32_t s3, int bits)
{
    return (f[0] * s0 + f[1] * s1 + f[2] * s2 + f[3] * s3 + (1 << (bits - 1))) >> bits;
}

static FORCE_INLINE void dwt2_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w,
                                  int src_stride, int dst_stride, bool wide, int bits, int i, int hvd_row,
                                  int col_in0, int col_in1)
{
    const DwtTaps f = dwt_taps();
    int **ind_y = buf->ind_y, **ind_x = buf->ind_x;
    int16_t *tmplo = buf->tmp_ref, *tmphi = tmplo + w;
    const int32_t half = 1 << (bits - 1);
    const int16x8_t v_half = vdupq_n_s16((int16_t)half);
    const int32x4_t neg_bits = vdupq_n_s32(-bits);
    size_t row[4];
    for (int k = 0; k < 4; k++)
        row[k] = (size_t)ind_y[k][i] * src_stride;

    int j = col_in0;
    if (col_in1 - col_in0 >= 8) {
        for (; j < col_in1; j += 8) {
            const int c = j + 8 <= col_in1 ? j : col_in1 - 8;
            int16x8_t s[4];
            for (int k = 0; k < 4; k++)
                s[k] = dwt_load(src, row[k] + c, wide, v_half);
            vst1q_s16(tmplo + c, dwt_vfilter(s, f.lo, neg_bits));
            vst1q_s16(tmphi + c, dwt_vfilter(s, f.hi, neg_bits));
        }
    }
    for (; j < col_in1; j++) {
        int32_t s[4];
        for (int k = 0; k < 4; k++)
            s[k] = (wide ? ((const uint16_t *)src)[row[k] + j] : ((const uint8_t *)src)[row[k] + j]) - half;
        tmplo[j] = dwt_tap4(dwt2_db2_coeffs_lo, s[0], s[1], s[2], s[3], bits);
        tmphi[j] = dwt_tap4(dwt2_db2_coeffs_hi, s[0], s[1], s[2], s[3], bits);
    }

    int32_t *a = dst->band_a32 + (size_t)i * dst_stride;
    int16_t *bv = dst->band_v + (size_t)hvd_row * dst_stride;
    int16_t *bh = dst->band_h + (size_t)hvd_row * dst_stride;
    int16_t *bd = dst->band_d + (size_t)hvd_row * dst_stride;
    const int w_half = (w + 1) / 2;
    const int c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int c1 = buf->dwt_col1 < w_half ? buf->dwt_col1 : w_half;
    const int vec_end = c1 < (w - 1) / 2 ? c1 : (w - 1) / 2;    /* the later columns reflect at the border */

    j = c0;
    while (j < c1) {
        if (j > 0 && vec_end - j > 0 && vec_end - 8 >= 1 && vec_end - 8 >= c0) {
            const int c = j + 8 <= vec_end ? j : vec_end - 8;
            const int16x8x2_t l0 = vld2q_s16(tmplo + 2 * c - 1), l1 = vld2q_s16(tmplo + 2 * c + 1);
            const int16x8x2_t h0 = vld2q_s16(tmphi + 2 * c - 1), h1 = vld2q_s16(tmphi + 2 * c + 1);
            const int16x8_t l[4] = { l0.val[0], l0.val[1], l1.val[0], l1.val[1] };
            const int16x8_t h[4] = { h0.val[0], h0.val[1], h1.val[0], h1.val[1] };
            const int16x8_t ll = dwt_hfilter(l, f.lo);
            vst1q_s32(a + c, vmovl_s16(vget_low_s16(ll)));
            vst1q_s32(a + c + 4, vmovl_high_s16(ll));
            vst1q_s16(bv + c, dwt_hfilter(l, f.hi));
            vst1q_s16(bh + c, dwt_hfilter(h, f.lo));
            vst1q_s16(bd + c, dwt_hfilter(h, f.hi));
            j = c + 8;
        } else {
            const int x0 = ind_x[0][j], x1 = ind_x[1][j], x2 = ind_x[2][j], x3 = ind_x[3][j];
            a[j] = (int16_t)dwt_tap4(dwt2_db2_coeffs_lo, tmplo[x0], tmplo[x1], tmplo[x2], tmplo[x3], 16);
            bv[j] = dwt_tap4(dwt2_db2_coeffs_hi, tmplo[x0], tmplo[x1], tmplo[x2], tmplo[x3], 16);
            bh[j] = dwt_tap4(dwt2_db2_coeffs_lo, tmphi[x0], tmphi[x1], tmphi[x2], tmphi[x3], 16);
            bd[j] = dwt_tap4(dwt2_db2_coeffs_hi, tmphi[x0], tmphi[x1], tmphi[x2], tmphi[x3], 16);
            j++;
        }
    }
}

void adm_dwt2_8_neon_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
        int src_stride, int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    (void) h;
    dwt2_row(src, dst, buf, w, src_stride, dst_stride, false, 8, i, hvd_row, col_in0, col_in1);
}

void adm_dwt2_16_neon_row(const void *src, const adm_dwt_band_t *dst, AdmBuffer *buf, int w, int h,
        int src_stride, int dst_stride, int i, int hvd_row, int col_in0, int col_in1)
{
    (void) h;
    dwt2_row(src, dst, buf, w, src_stride, dst_stride, true, buf->bpc, i, hvd_row, col_in0, col_in1);
}

/* 64 bit sums, rounded and narrowed. shift is 15 or 16 and known at compile time. */
static FORCE_INLINE int32x4_t dwt_filter_s32(const int32x4_t s[4], const int32x4_t f[4], const int shift)
{
    int64x2_t lo = vmull_s32(vget_low_s32(s[0]), vget_low_s32(f[0]));
    int64x2_t hi = vmull_high_s32(s[0], f[0]);
    for (int k = 1; k < 4; k++) {
        lo = vmlal_s32(lo, vget_low_s32(s[k]), vget_low_s32(f[k]));
        hi = vmlal_high_s32(hi, s[k], f[k]);
    }
    return shift == 15 ? vrshrn_high_n_s64(vrshrn_n_s64(lo, 15), hi, 15)
                       : vrshrn_high_n_s64(vrshrn_n_s64(lo, 16), hi, 16);
}

/* Without a shift only the low 32 bits of the sum are kept, so 32 bit arithmetic is exact. */
static FORCE_INLINE int32x4_t dwt_filter_s32_noshift(const int32x4_t s[4], const int32x4_t f[4])
{
    int32x4_t a = vmulq_s32(s[0], f[0]);
    for (int k = 1; k < 4; k++)
        a = vmlaq_s32(a, s[k], f[k]);
    return a;
}

static inline int32_t dwt_tap4_s64(const int16_t *f, int32_t s0, int32_t s1, int32_t s2, int32_t s3, int shift)
{
    const int64_t a = (int64_t)f[0] * s0 + (int64_t)f[1] * s1 + (int64_t)f[2] * s2 + (int64_t)f[3] * s3;
    return (int32_t)((a + (shift ? (int64_t)1 << (shift - 1) : 0)) >> shift);
}

static FORCE_INLINE void dwt2_s123_plane(const int32_t *src, const i4_adm_dwt_band_t *dst, AdmBuffer *buf, int w,
                                         int src_stride, int dst_stride, const int shift_vp, const int shift_hp,
                                         int i, int hvd_row, int col_in0, int col_in1)
{
    int **ind_y = buf->ind_y, **ind_x = buf->ind_x;
    int32_t *tmplo = buf->tmp_ref, *tmphi = tmplo + w;
    int32x4_t flo[4], fhi[4];
    const int32_t *row[4];
    for (int k = 0; k < 4; k++) {
        flo[k] = vdupq_n_s32(dwt2_db2_coeffs_lo[k]);
        fhi[k] = vdupq_n_s32(dwt2_db2_coeffs_hi[k]);
        row[k] = src + (size_t)ind_y[k][i] * src_stride;
    }

    int j = col_in0;
    if (col_in1 - col_in0 >= 4) {
        for (; j < col_in1; j += 4) {
            const int c = j + 4 <= col_in1 ? j : col_in1 - 4;
            int32x4_t s[4];
            for (int k = 0; k < 4; k++)
                s[k] = vld1q_s32(row[k] + c);
            vst1q_s32(tmplo + c, shift_vp ? dwt_filter_s32(s, flo, shift_vp) : dwt_filter_s32_noshift(s, flo));
            vst1q_s32(tmphi + c, shift_vp ? dwt_filter_s32(s, fhi, shift_vp) : dwt_filter_s32_noshift(s, fhi));
        }
    }
    for (; j < col_in1; j++) {
        tmplo[j] = dwt_tap4_s64(dwt2_db2_coeffs_lo, row[0][j], row[1][j], row[2][j], row[3][j], shift_vp);
        tmphi[j] = dwt_tap4_s64(dwt2_db2_coeffs_hi, row[0][j], row[1][j], row[2][j], row[3][j], shift_vp);
    }

    int32_t *a = dst->band_a + (size_t)i * dst_stride;
    int32_t *bv = dst->band_v + (size_t)hvd_row * dst_stride;
    int32_t *bh = dst->band_h + (size_t)hvd_row * dst_stride;
    int32_t *bd = dst->band_d + (size_t)hvd_row * dst_stride;
    const int w_half = (w + 1) / 2;
    const int c0 = buf->dwt_col0 > 0 ? buf->dwt_col0 : 0;
    const int c1 = buf->dwt_col1 < w_half ? buf->dwt_col1 : w_half;
    const int vec_end = c1 < (w - 1) / 2 ? c1 : (w - 1) / 2;

    j = c0;
    while (j < c1) {
        if (j > 0 && vec_end - j > 0 && vec_end - 4 >= 1 && vec_end - 4 >= c0) {
            const int c = j + 4 <= vec_end ? j : vec_end - 4;
            const int32x4x2_t l0 = vld2q_s32(tmplo + 2 * c - 1), l1 = vld2q_s32(tmplo + 2 * c + 1);
            const int32x4x2_t h0 = vld2q_s32(tmphi + 2 * c - 1), h1 = vld2q_s32(tmphi + 2 * c + 1);
            const int32x4_t l[4] = { l0.val[0], l0.val[1], l1.val[0], l1.val[1] };
            const int32x4_t h[4] = { h0.val[0], h0.val[1], h1.val[0], h1.val[1] };
            vst1q_s32(a + c, dwt_filter_s32(l, flo, shift_hp));
            vst1q_s32(bv + c, dwt_filter_s32(l, fhi, shift_hp));
            vst1q_s32(bh + c, dwt_filter_s32(h, flo, shift_hp));
            vst1q_s32(bd + c, dwt_filter_s32(h, fhi, shift_hp));
            j = c + 4;
        } else {
            const int x0 = ind_x[0][j], x1 = ind_x[1][j], x2 = ind_x[2][j], x3 = ind_x[3][j];
            a[j] = dwt_tap4_s64(dwt2_db2_coeffs_lo, tmplo[x0], tmplo[x1], tmplo[x2], tmplo[x3], shift_hp);
            bv[j] = dwt_tap4_s64(dwt2_db2_coeffs_hi, tmplo[x0], tmplo[x1], tmplo[x2], tmplo[x3], shift_hp);
            bh[j] = dwt_tap4_s64(dwt2_db2_coeffs_lo, tmphi[x0], tmphi[x1], tmphi[x2], tmphi[x3], shift_hp);
            bd[j] = dwt_tap4_s64(dwt2_db2_coeffs_hi, tmphi[x0], tmphi[x1], tmphi[x2], tmphi[x3], shift_hp);
            j++;
        }
    }
}

void adm_dwt2_s123_combined_neon_row(const int32_t *i4_ref_scale, const int32_t *i4_curr_dis, AdmBuffer *buf, int w, int h,
        int ref_stride, int dis_stride, int dst_stride, int scale, int i, int hvd_row, int col_in0, int col_in1)
{
    (void) h;
#define PLANES(vp, hp) do { \
        dwt2_s123_plane(i4_ref_scale, &buf->i4_ref_dwt2, buf, w, ref_stride, dst_stride, vp, hp, i, hvd_row, \
                        col_in0, col_in1); \
        dwt2_s123_plane(i4_curr_dis, &buf->i4_dis_dwt2, buf, w, dis_stride, dst_stride, vp, hp, i, hvd_row, \
                        col_in0, col_in1); \
    } while (0)
    if (scale == 1)
        PLANES(0, 15);
    else if (scale == 2)
        PLANES(16, 16);
    else
        PLANES(16, 15);
#undef PLANES
}

/* ---- decoupling ---- */

/* See adm_angle_flag(). The squares of the magnitudes are exact in double, so the comparison rounds as it does in C. */
static inline uint32x4_t angle_flag(float32x4_t ot, float32x4_t oo, float32x4_t tt)
{
    const float64x2_t cos_sq = vdupq_n_f64((float)ADM_COS_1DEG_SQ);
    const float64x2_t ot0 = vcvt_f64_f32(vget_low_f32(ot)), ot1 = vcvt_high_f64_f32(ot);
    const float64x2_t p0 = vmulq_f64(vmulq_f64(cos_sq, vcvt_f64_f32(vget_low_f32(oo))), vcvt_f64_f32(vget_low_f32(tt)));
    const float64x2_t p1 = vmulq_f64(vmulq_f64(cos_sq, vcvt_high_f64_f32(oo)), vcvt_high_f64_f32(tt));
    const uint32x4_t wide = vuzp1q_u32(vreinterpretq_u32_u64(vcgeq_f64(vmulq_f64(ot0, ot0), p0)),
                                       vreinterpretq_u32_u64(vcgeq_f64(vmulq_f64(ot1, ot1), p1)));
    return vandq_u32(vcgezq_f32(ot), wide);
}

/* k * o in 15 bits, then the gain limit: rst * gain up to t where the angle flag is set. */
static inline int32x4_t decouple_limit(int32x4_t rst, int32x4_t gained, int32x4_t t, int32x4_t o, int32x4_t k,
                                       uint32x4_t flag)
{
    const uint32x4_t on = vandq_u32(flag, vcgtzq_s32(k));
    rst = vbslq_s32(vandq_u32(on, vcgtzq_s32(o)), vminq_s32(gained, t), rst);
    return vbslq_s32(vandq_u32(on, vcltzq_s32(o)), vmaxq_s32(gained, t), rst);
}

static inline int32x4_t div_lookup4(const int32_t *lut, int16x4_t o)
{
    const uint64_t i = vget_lane_u64(vreinterpret_u64_s16(o), 0);
    int32x4_t v = vld1q_dup_s32(lut + (int16_t)i);
    v = vld1q_lane_s32(lut + (int16_t)(i >> 16), v, 1);
    v = vld1q_lane_s32(lut + (int16_t)(i >> 32), v, 2);
    return vld1q_lane_s32(lut + (int16_t)(i >> 48), v, 3);
}

static inline int32x4_t decouple4(int16x4_t o16, int16x4_t t16, uint32x4_t flag, int32_t gain, const int32_t *lut)
{
    const int32x4_t o = vmovl_s16(o16), t = vmovl_s16(t16), one = vdupq_n_s32(32768);
    /* (div * t + 2^14) >> 15 is (2 * div * (t << 16) + 2^31) >> 32 */
    int32x4_t k = vqrdmulhq_s32(div_lookup4(lut, o16), vshlq_n_s32(t, 16));
    k = vminq_s32(vmaxq_s32(k, vdupq_n_s32(0)), one);
    k = vbslq_s32(vceqzq_s32(o), one, k);
    const int32x4_t rst = vrshrq_n_s32(vmulq_s32(k, o), 15);
    return decouple_limit(rst, vmulq_n_s32(rst, gain), t, o, k, flag);
}

static inline bool gain_is_small_int(double gain)
{
    return gain >= 1.0 && gain <= 32767.0 && gain == (double)(int32_t)gain;
}

void adm_decouple_neon_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                           double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (right - left < 8 || !gain_is_small_int(adm_enhn_gain_limit)) {
        adm_decouple_row(buf, src_row, dst_row, left, right, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const size_t so = (size_t)src_row * stride, d = (size_t)dst_row * stride;
    const int16_t *ref[3] = { buf->ref_dwt2.band_h + so, buf->ref_dwt2.band_v + so, buf->ref_dwt2.band_d + so };
    const int16_t *dis[3] = { buf->dis_dwt2.band_h + so, buf->dis_dwt2.band_v + so, buf->dis_dwt2.band_d + so };
    int16_t *r[3] = { buf->decouple_r.band_h + d, buf->decouple_r.band_v + d, buf->decouple_r.band_d + d };
    int16_t *a[3] = { buf->decouple_a.band_h + d, buf->decouple_a.band_v + d, buf->decouple_a.band_d + d };
    const int32_t *lut = adm_div_lookup + 32768;
    const int32_t gain = (int32_t)adm_enhn_gain_limit;

    for (int jv = left; jv < right; jv += 8) {
        const int j = jv + 8 <= right ? jv : right - 8;
        int16x8_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = vld1q_s16(ref[b] + j);
            t[b] = vld1q_s16(dis[b] + j);
        }
        uint32x4_t flag[2];
        /* Only 2^31 saturates, and both it and 2^31 - 1 are 2^31 in single precision. */
#define DOT(x, y, part) vcvtq_f32_s32(vqaddq_s32(vmull_##part(x[0], y[0]), vmull_##part(x[1], y[1])))
#define vmull_lo(p, q) vmull_s16(vget_low_s16(p), vget_low_s16(q))
#define vmull_hi(p, q) vmull_high_s16(p, q)
        flag[0] = angle_flag(DOT(o, t, lo), DOT(o, o, lo), DOT(t, t, lo));
        flag[1] = angle_flag(DOT(o, t, hi), DOT(o, o, hi), DOT(t, t, hi));
#undef DOT
#undef vmull_lo
#undef vmull_hi
        for (int b = 0; b < 3; b++) {
            const int32x4_t r0 = decouple4(vget_low_s16(o[b]), vget_low_s16(t[b]), flag[0], gain, lut);
            const int32x4_t r1 = decouple4(vget_high_s16(o[b]), vget_high_s16(t[b]), flag[1], gain, lut);
            const int16x8_t rst = vuzp1q_s16(vreinterpretq_s16_s32(r0), vreinterpretq_s16_s32(r1));
            vst1q_s16(r[b] + j, rst);
            vst1q_s16(a[b] + j, vsubq_s16(t[b], rst));
        }
    }
}

static inline float32x4_t dot_s64_f32(int32x4_t a0, int32x4_t b0, int32x4_t a1, int32x4_t b1)
{
    const int64x2_t lo = vmlal_s32(vmull_s32(vget_low_s32(a0), vget_low_s32(b0)), vget_low_s32(a1), vget_low_s32(b1));
    const int64x2_t hi = vmlal_high_s32(vmull_high_s32(a0, b0), a1, b1);
    return vcvt_high_f32_f64(vcvt_f32_f64(vcvtq_f64_s64(lo)), vcvtq_f64_s64(hi));
}

static inline int32x4_t decouple4_s123(int32x4_t o, int32x4_t t, uint32x4_t flag, int32_t gain, const int32_t *lut)
{
    const int32x4_t one = vdupq_n_s32(32768);
    const uint32x4_t abs_o = vreinterpretq_u32_s32(vabsq_s32(o));
    /* get_best15_from32() where the denominator has more than 15 bits */
    const int32x4_t shift = vmaxq_s32(vsubq_s32(vdupq_n_s32(17), vreinterpretq_s32_u32(vclzq_u32(abs_o))), vdupq_n_s32(0));
    const uint32x4_t idx = vrshlq_u32(abs_o, vnegq_s32(shift));
    int32x4_t div = vld1q_dup_s32(lut + vgetq_lane_u32(idx, 0));
    div = vld1q_lane_s32(lut + vgetq_lane_u32(idx, 1), div, 1);
    div = vld1q_lane_s32(lut + vgetq_lane_u32(idx, 2), div, 2);
    div = vld1q_lane_s32(lut + vgetq_lane_u32(idx, 3), div, 3);
    div = vbslq_s32(vcltzq_s32(o), vnegq_s32(div), div);

    const int32x4_t neg = vsubq_s32(vdupq_n_s32(-15), shift);
    const int64x2_t k0 = vrshlq_s64(vmull_s32(vget_low_s32(div), vget_low_s32(t)), vmovl_s32(vget_low_s32(neg)));
    const int64x2_t k1 = vrshlq_s64(vmull_high_s32(div, t), vmovl_high_s32(neg));
    int32x4_t k = vqmovn_high_s64(vqmovn_s64(k0), k1);
    k = vminq_s32(vmaxq_s32(k, vdupq_n_s32(0)), one);
    k = vbslq_s32(vceqzq_s32(o), one, k);

    const int32x4_t rst = vrshrn_high_n_s64(vrshrn_n_s64(vmull_s32(vget_low_s32(k), vget_low_s32(o)), 15),
                                            vmull_high_s32(k, o), 15);
    const int32x4_t gained = gain == 1 ? rst :
        vqmovn_high_s64(vqmovn_s64(vmull_n_s32(vget_low_s32(rst), gain)), vmull_high_n_s32(rst, gain));
    return decouple_limit(rst, gained, t, o, k, flag);
}

void adm_decouple_s123_neon_row(AdmBuffer *buf, int src_row, int dst_row, int left, int right, int stride,
                                double adm_enhn_gain_limit, int32_t *adm_div_lookup)
{
    if (right - left < 4 || !gain_is_small_int(adm_enhn_gain_limit)) {
        adm_decouple_s123_row(buf, src_row, dst_row, left, right, stride, adm_enhn_gain_limit, adm_div_lookup);
        return;
    }
    const i4_adm_dwt_band_t *rf = &buf->i4_ref_dwt2, *di = &buf->i4_dis_dwt2;
    const i4_adm_dwt_band_t *dr = &buf->i4_decouple_r, *da = &buf->i4_decouple_a;
    const size_t so = (size_t)src_row * stride, d = (size_t)dst_row * stride;
    const int32_t *ref[3] = { rf->band_h + so, rf->band_v + so, rf->band_d + so };
    const int32_t *dis[3] = { di->band_h + so, di->band_v + so, di->band_d + so };
    int32_t *r[3] = { dr->band_h + d, dr->band_v + d, dr->band_d + d };
    int32_t *a[3] = { da->band_h + d, da->band_v + d, da->band_d + d };
    const int32_t *lut = adm_div_lookup + 32768;
    const int32_t gain = (int32_t)adm_enhn_gain_limit;

    for (int jv = left; jv < right; jv += 4) {
        const int j = jv + 4 <= right ? jv : right - 4;
        int32x4_t o[3], t[3];
        for (int b = 0; b < 3; b++) {
            o[b] = vld1q_s32(ref[b] + j);
            t[b] = vld1q_s32(dis[b] + j);
        }
        /* Below 2^26 the sums of the angle test are exact in double, so they round to single precision once. */
        const uint32x4_t mag = vorrq_u32(vorrq_u32(vreinterpretq_u32_s32(vabsq_s32(o[0])), vreinterpretq_u32_s32(vabsq_s32(o[1]))),
                                         vorrq_u32(vreinterpretq_u32_s32(vabsq_s32(t[0])), vreinterpretq_u32_s32(vabsq_s32(t[1]))));
        if (vmaxvq_u32(mag) >= 1u << 26) {
            adm_decouple_s123_row(buf, src_row, dst_row, j, j + 4, stride, adm_enhn_gain_limit, adm_div_lookup);
            continue;
        }
        const uint32x4_t flag = angle_flag(dot_s64_f32(o[0], t[0], o[1], t[1]), dot_s64_f32(o[0], o[0], o[1], o[1]),
                                           dot_s64_f32(t[0], t[0], t[1], t[1]));
        for (int b = 0; b < 3; b++) {
            const int32x4_t rst = decouple4_s123(o[b], t[b], flag, gain, lut);
            vst1q_s32(r[b] + j, rst);
            vst1q_s32(a[b] + j, vsubq_s32(t[b], rst));
        }
    }
}

/* ---- contrast denominator ---- */

void adm_csf_den_scale_neon_row(const adm_dwt_band_t *src, int row, int left, int right, int src_stride, uint64_t out[3])
{
    const int16_t *band[3] = { src->band_h + (size_t)row * src_stride, src->band_v + (size_t)row * src_stride,
                               src->band_d + (size_t)row * src_stride };
    const int end = left + ((right - left) & ~7);
    uint64_t tail[3];
    adm_csf_den_scale_row(src, row, end, right, src_stride, tail);
    for (int b = 0; b < 3; b++) {
        uint64x2_t s0 = vdupq_n_u64(0), s1 = s0;
        for (int j = left; j < end; j += 8) {
            const uint16x8_t x = vreinterpretq_u16_s16(vabsq_s16(vld1q_s16(band[b] + j)));
            const uint32x4_t x0 = vmovl_u16(vget_low_u16(x)), x1 = vmovl_high_u16(x);
            const uint32x4_t q0 = vmull_u16(vget_low_u16(x), vget_low_u16(x)), q1 = vmull_high_u16(x, x);
            s0 = vmlal_u32(s0, vget_low_u32(q0), vget_low_u32(x0));
            s1 = vmlal_high_u32(s1, q0, x0);
            s0 = vmlal_u32(s0, vget_low_u32(q1), vget_low_u32(x1));
            s1 = vmlal_high_u32(s1, q1, x1);
        }
        out[b] = tail[b] + vaddvq_u64(vaddq_u64(s0, s1));
    }
}

void adm_csf_den_s123_neon_row(const i4_adm_dwt_band_t *src, int scale, int row, int left, int right, int src_stride,
        uint32_t shift_cub, uint64_t out[3])
{
    const int32_t *band[3] = { src->band_h + (size_t)row * src_stride, src->band_v + (size_t)row * src_stride,
                               src->band_d + (size_t)row * src_stride };
    const int end = left + ((right - left) & ~3);
    const int shift_sq = scale == 2 ? 30 : 31;
    const uint64x2_t add_sq = vdupq_n_u64((uint64_t)1 << shift_sq);
    const int64x2_t neg_sq = vdupq_n_s64(-shift_sq), neg_cub = vdupq_n_s64(-(int64_t)shift_cub);
    uint64_t tail[3];
    adm_csf_den_s123_row(src, scale, row, end, right, src_stride, shift_cub, tail);
    for (int b = 0; b < 3; b++) {
        uint64x2_t s = vdupq_n_u64(0);
        for (int j = left; j < end; j += 4) {
            const uint32x4_t x = vreinterpretq_u32_s32(vabsq_s32(vld1q_s32(band[b] + j)));
            const uint32x2_t q0 = vmovn_u64(vshlq_u64(vmlal_u32(add_sq, vget_low_u32(x), vget_low_u32(x)), neg_sq));
            const uint32x2_t q1 = vmovn_u64(vshlq_u64(vmlal_high_u32(add_sq, x, x), neg_sq));
            s = vaddq_u64(s, vrshlq_u64(vmull_u32(q0, vget_low_u32(x)), neg_cub));
            s = vaddq_u64(s, vrshlq_u64(vmull_u32(q1, vget_high_u32(x)), neg_cub));
        }
        out[b] = tail[b] + vaddvq_u64(s);
    }
}

/* ---- contrast masking ---- */

typedef struct CmFactor { int16x8_t mul[3]; int16x8_t whole[3]; } CmFactor;

/* A factor is split so that the part that is multiplied fits in a signed 16 bit lane:
 * (dec * (2^15 + r) + 2^14) >> 15 is dec + ((dec * r + 2^14) >> 15). */
static inline CmFactor cm_factor(const uint16_t rf[3])
{
    CmFactor f;
    for (int b = 0; b < 2; b++) {
        f.mul[b] = vdupq_n_s16(rf[b] & 0x7fff);
        f.whole[b] = vreinterpretq_s16_u16(vdupq_n_u16(rf[b] & 0x8000 ? 0xffff : 0));
    }
    f.mul[2] = vdupq_n_s16((int16_t)rf[2]);
    f.whole[2] = vreinterpretq_s16_u16(vdupq_n_u16(rf[2] & 0x8000 ? 0xffff : 0));
    return f;
}

static inline void cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int16_t *const dec[3], const uint16_t rfactor[3],
                              int row, int stride, int col0, int n, const int32_t *t_a, const int32_t *t_b, int32_t *t_dst)
{
    const CmFactor f = cm_factor(rfactor);
    const size_t off = (size_t)row * stride + col0;
    for (int pv = 0; pv < n; pv += 8) {
        const int p = pv + 8 <= n ? pv : n - 8;
        int16x8_t x[3];
        for (int b = 0; b < 3; b++)
            x[b] = vld1q_s16(dec[b] + off + p);
        for (int b = 0; b < 2; b++)
            x[b] = vaddq_s16(vqrdmulhq_s16(x[b], f.mul[b]), vandq_s16(x[b], f.whole[b]));
        /* (y + 65535) >> 17 */
        const int32x4_t rnd = vdupq_n_s32(65535);
        const int16x8_t hd = vaddhn_high_s32(vaddhn_s32(vmull_s16(vget_low_s16(x[2]), vget_low_s16(f.mul[2])), rnd),
                                             vmull_high_s16(x[2], f.mul[2]), rnd);
        x[2] = vshrq_n_s16(vaddq_s16(hd, vandq_s16(x[2], f.whole[2])), 1);

        int32x4_t s0 = vdupq_n_s32(0), s1 = s0, c0 = s0, c1 = s0;
        for (int b = 0; b < 3; b++) {
            const uint16x8_t a = vreinterpretq_u16_s16(vabsq_s16(x[b]));
            const uint32x4_t m0 = vmull_n_u16(vget_low_u16(a), ONE_BY_30), m1 = vmull_high_n_u16(a, ONE_BY_30);
            const int16x8_t flt = vreinterpretq_s16_u16(vrshrn_high_n_u32(vrshrn_n_u32(m0, 12), m1, 12));
            s0 = vaddw_s16(s0, vget_low_s16(flt));
            s1 = vaddw_high_s16(s1, flt);
            if (cen_dst) {
                const int16x8_t ang = vreinterpretq_s16_u16(vrshrn_high_n_u32(vrshrn_n_u32(m0, 11), m1, 11));
                c0 = vaddq_s32(c0, vsubl_s16(vget_low_s16(ang), vget_low_s16(flt)));
                c1 = vaddq_s32(c1, vsubl_high_s16(ang, flt));
            }
        }
        vst1q_s32(sum_dst + p, s0);
        vst1q_s32(sum_dst + p + 4, s1);
        if (cen_dst) {
            vst1q_s32(cen_dst + p, c0);
            vst1q_s32(cen_dst + p + 4, c1);
        }
        if (t_dst) {
            vst1q_s32(t_dst + p, vaddq_s32(vaddq_s32(vld1q_s32(t_a + p), vld1q_s32(t_b + p)), s0));
            vst1q_s32(t_dst + p + 4, vaddq_s32(vaddq_s32(vld1q_s32(t_a + p + 4), vld1q_s32(t_b + p + 4)), s1));
        }
    }
}

static inline void i4_cm_row_csf(int32_t *sum_dst, int32_t *cen_dst, int32_t *const dec[3], const uint32_t rfactor[3],
                                 int row, int stride, int col0, int n)
{
    const size_t off = (size_t)row * stride + col0;
    const int64x2_t add_flt = vdupq_n_s64(INT32_MIN);
    const int32x4_t k30 = vdupq_n_s32(143165577), k15 = vdupq_n_s32(I4_ONE_BY_15);
    for (int pv = 0; pv < n; pv += 4) {
        const int p = pv + 4 <= n ? pv : n - 4;
        int32x4_t s = vdupq_n_s32(0), c = s;
        for (int b = 0; b < 3; b++) {
            const int32x4_t x = vld1q_s32(dec[b] + off + p), rf = vdupq_n_s32((int32_t)rfactor[b]);
            const int32x4_t a = vabsq_s32(vrshrn_high_n_s64(vrshrn_n_s64(vmull_s32(vget_low_s32(x), vget_low_s32(rf)), 28),
                                                            vmull_high_s32(x, rf), 28));
            const int32x4_t flt = vshrn_high_n_s64(vshrn_n_s64(vmlal_s32(add_flt, vget_low_s32(a), vget_low_s32(k30)), 32),
                                                   vmlal_high_s32(add_flt, a, k30), 32);
            s = vaddq_s32(s, flt);
            if (cen_dst) {
                const int32x4_t ang = vshrn_high_n_s64(vshrn_n_s64(vmlal_s32(add_flt, vget_low_s32(a), vget_low_s32(k15)), 32),
                                                       vmlal_high_s32(add_flt, a, k15), 32);
                c = vaddq_s32(c, vsubq_s32(ang, flt));
            }
        }
        vst1q_s32(sum_dst + p, s);
        if (cen_dst)
            vst1q_s32(cen_dst + p, c);
    }
}

/* The columns outside the band mirror their neighbours. */
static inline void cm_pad(int32_t *v, int n_t, bool pad)
{
    if (pad && v) {
        v[0] = v[2];
        v[n_t - 1] = v[n_t - 2];
    }
}

static inline int64x2_t cm_cube(int64x2_t acc, int32x4_t x, int64x2_t neg_sq, int64x2_t neg_cub)
{
    const int32x2_t q0 = vmovn_s64(vrshlq_s64(vmull_s32(vget_low_s32(x), vget_low_s32(x)), neg_sq));
    const int32x2_t q1 = vmovn_s64(vrshlq_s64(vmull_high_s32(x, x), neg_sq));
    acc = vaddq_s64(acc, vrshlq_s64(vmull_s32(q0, vget_low_s32(x)), neg_cub));
    return vaddq_s64(acc, vrshlq_s64(vmull_s32(q1, vget_high_s32(x)), neg_cub));
}

static inline int32x4_t cm_threshold(const int32_t *t_row, const int32_t *cen, int q)
{
    return vaddq_s32(vaddq_s32(vld1q_s32(t_row + q), vld1q_s32(t_row + q + 1)),
                     vaddq_s32(vld1q_s32(t_row + q + 2), vld1q_s32(cen + q + 1)));
}

/* Keeps the lanes that a last, overlapping vector has not added yet. */
static inline int32x4_t cm_keep(int q, int qv)
{
    static const int32_t mask[8] = { 0, 0, 0, 0, -1, -1, -1, -1 };
    return vld1q_s32(mask + 4 - (qv - q));
}

static inline void cm_accum_row(int64_t inner[3], const int16_t *const x[3], const uint16_t rfactor[3],
                                const int32_t *t_row, const int32_t *cen, int n, uint32_t shift_hv, uint32_t shift_d)
{
    static const int sub[3] = { 10, 10, 12 }, sq[3] = { 29, 29, 30 };
    const uint32_t cub[3] = { shift_hv, shift_hv, shift_d };
    int64x2_t acc[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
    for (int qv = 0; qv < n; qv += 4) {
        const int q = qv + 4 <= n ? qv : n - 4;
        const int32x4_t keep = cm_keep(q, qv);
        const int32x4_t thr = cm_threshold(t_row, cen, q);
        for (int b = 0; b < 3; b++) {
            const uint16x4_t a = vreinterpret_u16_s16(vabs_s16(vld1_s16(x[b] + q)));
            int32x4_t v = vreinterpretq_s32_u32(vmull_n_u16(a, rfactor[b]));
            v = vsubq_s32(v, vshlq_s32(thr, vdupq_n_s32(sub[b])));
            v = vandq_s32(vmaxq_s32(v, vdupq_n_s32(0)), keep);
            acc[b] = cm_cube(acc[b], v, vdupq_n_s64(-sq[b]), vdupq_n_s64(-(int64_t)cub[b]));
        }
    }
    for (int b = 0; b < 3; b++)
        inner[b] = vaddvq_s64(acc[b]);
}

static inline void i4_cm_accum_row(int64_t inner[3], const int32_t *const x[3], const uint32_t rfactor[3],
                                   const int32_t *t_row, const int32_t *cen, int n, uint32_t shift_cub)
{
    const int64x2_t neg_sq = vdupq_n_s64(-30), neg_cub = vdupq_n_s64(-(int64_t)shift_cub);
    int64x2_t acc[3] = { vdupq_n_s64(0), vdupq_n_s64(0), vdupq_n_s64(0) };
    for (int qv = 0; qv < n; qv += 4) {
        const int q = qv + 4 <= n ? qv : n - 4;
        const int32x4_t keep = cm_keep(q, qv);
        const int32x4_t thr = cm_threshold(t_row, cen, q);
        for (int b = 0; b < 3; b++) {
            const int32x4_t s = vld1q_s32(x[b] + q), rf = vdupq_n_s32((int32_t)rfactor[b]);
            int32x4_t v = vrshrn_high_n_s64(vrshrn_n_s64(vmull_s32(vget_low_s32(s), vget_low_s32(rf)), 28),
                                            vmull_high_s32(s, rf), 28);
            v = vsubq_s32(vabsq_s32(v), thr);
            v = vandq_s32(vmaxq_s32(v, vdupq_n_s32(0)), keep);
            acc[b] = cm_cube(acc[b], v, neg_sq, neg_cub);
        }
    }
    for (int b = 0; b < 3; b++)
        inner[b] = vaddvq_s64(acc[b]);
}

static inline void cm_sum_rows(int32_t *dst, int32_t *const rows[3], int n)
{
    int q = 0;
    for (; q + 4 <= n; q += 4)
        vst1q_s32(dst + q, vaddq_s32(vaddq_s32(vld1q_s32(rows[0] + q), vld1q_s32(rows[1] + q)), vld1q_s32(rows[2] + q)));
    for (; q < n; q++)
        dst[q] = rows[0][q] + rows[1][q] + rows[2][q];
}

/*
 * The rolling pipeline of adm_dwt_decouple_cm() and i4_adm_dwt_decouple_cm(): one row of every stage at a time.
 * i4 selects the 32 bit bands of the scales 1 to 3 and is known at compile time.
 */
static FORCE_INLINE void decouple_cm(AdmBuffer *buf, int w, int h, int stride, const bool i4, int scale,
                                     const AdmCsf *const csf[2], int n_vd, int64_t accum[4][3],
                                     const uint32_t shift_cub[3])
{
    const int np = 2 * n_vd;
    const int left = w * ADM_BORDER_FACTOR - 0.5, top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;
    const bool edge_c = left <= 0, edge_r = top <= 0;
    const int start_col = edge_c ? 0 : left, end_col = edge_c ? w : right;
    const int start_row = edge_r ? 0 : top, end_row = edge_r ? h : bottom;
    const int n_out = end_col - start_col, n_t = n_out + 2, n_tp = (n_t + 15) & ~15;
    const uint32_t shift_accum = (uint32_t)ceil(log2(h));
    const int64_t add_accum = shift_accum ? (int64_t)1 << (shift_accum - 1) : 0;
    const uint64_t den_add = buf->den_shift_accum ? (uint64_t)1 << (buf->den_shift_accum - 1) : 0;

    int dec_left, dec_right, in0 = 0, in1 = 0;
    adm_decouple_cols(w, &dec_left, &dec_right);
    dwt2_tap_range(buf->pipe_w, buf->dwt_col0 > 0 ? buf->dwt_col0 : 0, buf->dwt_col1 < w ? buf->dwt_col1 : w, &in0, &in1);
    const int pipe_r0 = buf->dwt_row0 > 0 ? buf->dwt_row0 : 0;
    const int pipe_r1 = buf->dwt_row1 < h ? buf->dwt_row1 : h;

    int32_t *row_sum[4][3], *t_row[4], *cen_cur[4], *cen_next[4];
    for (int p = 0; p < np; p++) {
        int32_t *base = buf->cm_scratch + (size_t)p * 6 * n_tp;
        for (int k = 0; k < 3; k++)
            row_sum[p][k] = base + k * n_tp;
        t_row[p] = base + 3 * n_tp;
        cen_cur[p] = base + 4 * n_tp;
        cen_next[p] = base + 5 * n_tp;
    }

    /* The restored image is masked by the additive impairment, and the other way around. */
    const adm_dwt_band_t *const d16[2] = { &buf->decouple_r, &buf->decouple_a };
    const i4_adm_dwt_band_t *const d32[2] = { &buf->i4_decouple_r, &buf->i4_decouple_a };

#define DWT_ROW(r) do { \
        if (i4) \
            adm_dwt2_s123_combined_neon_row(buf->pipe_ref_src, buf->pipe_dis_src, buf, buf->pipe_w, buf->pipe_h, \
                                            buf->pipe_ref_stride, buf->pipe_dis_stride, stride, scale, (r), \
                                            ADM_RING_ROW(r), in0, in1); \
        else \
            adm_pipe_dwt_row(buf, (r), stride, in0, in1); \
    } while (0)
#define DEC_ROW(r) do { \
        const int ring = ADM_RING_ROW(r); \
        DWT_ROW(r); \
        if (i4) \
            adm_decouple_s123_neon_row(buf, ring, ring, dec_left, dec_right, stride, buf->enhn_gain_limit, buf->div_lookup); \
        else \
            adm_decouple_neon_row(buf, ring, ring, dec_left, dec_right, stride, buf->enhn_gain_limit, buf->div_lookup); \
        if ((r) >= top && (r) < bottom) { \
            uint64_t ds[3]; \
            if (i4) \
                adm_csf_den_s123_neon_row(&buf->i4_ref_dwt2, scale, ring, left, right, stride, buf->den_shift_cub, ds); \
            else \
                adm_csf_den_scale_neon_row(&buf->ref_dwt2, ring, left, right, stride, ds); \
            for (int k = 0; k < 3; k++) \
                buf->den_accum[k] += (ds[k] + den_add) >> buf->den_shift_accum; \
        } \
    } while (0)
#define CSF_ROW(p, r, sum, cen) do { \
        const int l = edge_c, n = n_t - 2 * l; \
        int32_t *const s_ = (sum), *const c_ = (cen); \
        if (i4) { \
            const i4_adm_dwt_band_t *m = d32[!((p) & 1)]; \
            int32_t *const dec[3] = { m->band_h, m->band_v, m->band_d }; \
            i4_cm_row_csf(s_ + l, c_ ? c_ + l : NULL, dec, csf[(p) >> 1]->rfactor, ADM_RING_ROW(r), stride, \
                          start_col - 1 + l, n); \
        } else { \
            const adm_dwt_band_t *m = d16[!((p) & 1)]; \
            int16_t *const dec[3] = { m->band_h, m->band_v, m->band_d }; \
            cm_row_csf(s_ + l, c_ ? c_ + l : NULL, dec, csf[(p) >> 1]->i_rfactor, ADM_RING_ROW(r), stride, \
                       start_col - 1 + l, n, NULL, NULL, NULL); \
        } \
        cm_pad(s_, n_t, edge_c); \
        cm_pad(c_, n_t, edge_c); \
    } while (0)

    for (int r = pipe_r0; r < start_row - 1; r++)
        DWT_ROW(r);
    if (!edge_r)
        DEC_ROW(start_row - 1);
    DEC_ROW(start_row);
    for (int p = 0; p < np; p++) {
        if (!edge_r)
            CSF_ROW(p, start_row - 1, row_sum[p][0], NULL);
        CSF_ROW(p, start_row, row_sum[p][1], cen_cur[p]);
    }

    for (int i = start_row; i < end_row; i++) {
        const bool last = edge_r && i == h - 1;
        if (!last)
            DEC_ROW(i + 1);
        for (int p = 0; p < np; p++) {
            if (last)
                memcpy(row_sum[p][2], row_sum[p][1], n_t * sizeof(int32_t));
            else
                CSF_ROW(p, i + 1, row_sum[p][2], cen_next[p]);
            if (edge_r && i == 0)
                memcpy(row_sum[p][0], row_sum[p][2], n_t * sizeof(int32_t));
            cm_sum_rows(t_row[p], row_sum[p], n_t);

            const size_t off = (size_t)ADM_RING_ROW(i) * stride + start_col;
            int64_t inner[3];
            if (i4) {
                const i4_adm_dwt_band_t *s = d32[p & 1];
                const int32_t *const x[3] = { s->band_h + off, s->band_v + off, s->band_d + off };
                i4_cm_accum_row(inner, x, csf[p >> 1]->rfactor, t_row[p], cen_cur[p], n_out, shift_cub[0]);
            } else {
                const adm_dwt_band_t *s = d16[p & 1];
                const int16_t *const x[3] = { s->band_h + off, s->band_v + off, s->band_d + off };
                cm_accum_row(inner, x, csf[p >> 1]->i_rfactor, t_row[p], cen_cur[p], n_out, shift_cub[0], shift_cub[2]);
            }
            for (int k = 0; k < 3; k++)
                accum[p][k] += (inner[k] + add_accum) >> shift_accum;

            int32_t *oldest = row_sum[p][0];
            row_sum[p][0] = row_sum[p][1];
            row_sum[p][1] = row_sum[p][2];
            row_sum[p][2] = oldest;
            int32_t *done = cen_cur[p];
            cen_cur[p] = cen_next[p];
            cen_next[p] = done;
        }
    }
    for (int r = end_row + 1; r < pipe_r1; r++)
        DWT_ROW(r);
#undef CSF_ROW
#undef DEC_ROW
#undef DWT_ROW
}

/* Below this the shift of the cubes is not positive, or a row is shorter than a vector. */
static inline bool cm_too_small(int w, int h)
{
    return w <= 16 || h < 4;
}

static inline void cm_scores(int64_t accum[4][3], const double div[3], int w, int h, const AdmCsf *const csf[2], int n_vd,
                             float num[2], float aim[2])
{
    const int left = w * ADM_BORDER_FACTOR - 0.5, top = h * ADM_BORDER_FACTOR - 0.5;
    const int right = w - left, bottom = h - top;
    for (int p = 0; p < 2 * n_vd; p++) {
        const double nw = (p & 1) ? 0.0 : csf[p >> 1]->noise_weight;
        float s[3];
        for (int k = 0; k < 3; k++)
            s[k] = powf((float)(accum[p][k] / div[k]), 1.0f / 3.0f) + powf((bottom - top) * (right - left) * nw, 1.0f / 3.0f);
        ((p & 1) ? aim : num)[p >> 1] = s[0] + s[1] + s[2];
    }
}

void adm_dwt_decouple_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    if (cm_too_small(w, h)) {
        adm_dwt_decouple_cm(buf, w, h, src_stride, csf, n_vd, num, aim);
        return;
    }
    const uint32_t hv = (uint32_t)ceil(log2(w) - 4), d = (uint32_t)ceil(log2(w) - 3), acc = (uint32_t)ceil(log2(h));
    const uint32_t shift_cub[3] = { hv, hv, d };
    int64_t accum[4][3] = { { 0 } };
    decouple_cm(buf, w, h, src_stride, false, 0, csf, n_vd, accum, shift_cub);
    const double div[3] = { pow(2, (52 - hv - acc)), pow(2, (52 - hv - acc)), pow(2, (57 - d - acc)) };
    cm_scores(accum, div, w, h, csf, n_vd, num, aim);
}

void i4_adm_dwt_decouple_cm_neon(AdmBuffer *buf, int w, int h, int src_stride, int scale, const AdmCsf *const csf[2], int n_vd,
        float num[2], float aim[2])
{
    bool wide_factor = false;
    for (int v = 0; v < n_vd; v++)
        for (int b = 0; b < 3; b++)
            wide_factor |= csf[v]->rfactor[b] > INT32_MAX;
    if (cm_too_small(w, h) || wide_factor) {
        i4_adm_dwt_decouple_cm(buf, w, h, src_stride, scale, csf, n_vd, num, aim);
        return;
    }
    static const int final_bits[3] = { 45, 39, 36 };
    const uint32_t cub = (uint32_t)ceil(log2(w)), acc = (uint32_t)ceil(log2(h));
    const uint32_t shift_cub[3] = { cub, cub, cub };
    int64_t accum[4][3] = { { 0 } };
    decouple_cm(buf, w, h, src_stride, true, scale, csf, n_vd, accum, shift_cub);
    const double d = pow(2, (final_bits[scale - 1] - (int)cub - (int)acc));
    const double div[3] = { d, d, d };
    cm_scores(accum, div, w, h, csf, n_vd, num, aim);
}
