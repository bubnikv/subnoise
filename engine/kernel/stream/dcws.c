/* SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE) */
/* Streaming kernel for a stream-ready narrow conformer (docs/STREAMING_KERNEL.md), optimised.
 *
 * Same results as the scalar reference dcws_ref.c (and one PyTorch pass over the whole stream), restructured for
 * throughput (profiled on real air: engine/kernel/bench/kbench.c, docs/KERNEL_PROFILE.md):
 *  - many channels per call (dcws_push_multi): every position-independent step (front-end convolutions as im2col
 *    products, projections, FFNs, q/k/v, GLU, output head) runs as ONE GEMM over the ready frames of all channels;
 *  - GEMM micro-kernels for every row count 1..6, each with enough columns for 8-12 independent FMA chains
 *    (AVX2+FMA; NEON 6x16 on AArch64, 6x8 on AArch32 and SSE; portable C), so a pass's last rows do not fall back to a latency-bound loop;
 *  - attention in blocks of consecutive queries of one head over their common key window (keys transposed in a
 *    doubled ring: contiguous, no modulo), the relative bias read in place, values accumulated in registers;
 *  - the depthwise convolution vectorised over channels; exponentials by an inline Cephes polynomial (8-float
 *    vectors on every SIMD ISA: AVX2, SSE, NEON);
 *  - the running input normalisation in C (exactly features.running_normalize: q90 level and q20 floor of the
 *    trailing 3 s by selection, recomputed every 8 frames; the first second uses the first second);
 *  - ring indices by Lemire's fastmod (no division); bounded state: each stage takes at most MAXP frames per pass,
 *    so rings of fixed size suffice (key/value history: left + right + 2 MAXP + 4 frames; the rest:
 *    max(right, 2 k/2) + 2 MAXP + 4). Frame counters are 32-bit inside the rings: 2^32 frames (2 years) a stream.
 *
 * Interface contract: a push or flush never drops output. Each channel's output buffer must hold every frame the
 * call could release (dcws_out_capacity / dcws_flush_capacity); otherwise the call returns -2 before consuming
 * anything, and the caller retries with room. Outputs per frame: 42 log-probabilities and the key-down LOGIT
 * (apply a sigmoid for a probability). Scratch space is one workspace per calling thread, reused across calls
 * (dcws_release_workspace frees it). -1: out of memory.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(DCWS_NO_SIMD)                             /* portable C only (parity reference) */
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ISA_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define ISA_NEON 1
#elif defined(__SSE2__)                                /* every x86-64; 32-bit x86 with -msse2 */
#include <emmintrin.h>
#define ISA_SSE 1
#endif
#if ISA_AVX2 || ISA_NEON || ISA_SSE
#define ISA_V8 1
#endif

#ifndef DCWS_API
#define DCWS_API __attribute__((visibility("default")))
#endif
#define INLINE static inline __attribute__((always_inline))
#ifndef MAXP
#define MAXP 16        /* frames per stage per pass */
#endif
#define CHUNK (2 * MAXP)   /* input frames per channel per push step (stride 2: MAXP output frames) */

typedef struct {                                       /* y = x W^T + b; wt [k][np] (transposed, zero padded) */
    int k, n, np;
    float *wt, *b;
    int q8, kp;                                        /* int8 (dcws_set_int8): kp = k rounded up to 4 */
    int8_t *wq;                                        /* [kp / 4][np][4]: per output channel symmetric */
    float *ws;                                         /* [np] weight scales */
    int32_t *wsum;                                     /* [np] column sums of wq (the u8 offset's correction) */
} lin;
typedef struct { uint32_t cap; uint64_t M; } ring_t;    /* capacity and its fastmod constant */

typedef struct {
    const float *ln1g, *ln1b, *ln2g, *ln2b;            /* FFN1 norm, FFN2 norm */
    lin f1a, f1b, f2a, f2b, qkv, wo, pi, po;
    const float *lnag, *lnab, *lncg, *lncb, *lnfg, *lnfb, *rel;
    float *wdw_t, *bdw;                                /* depthwise [k][d] (transposed), bias [d] */
    int rate, left, right;                             /* multirate: frame period 1 / 2, band in its own frames */
    lin dn;                                            /* rate 2: pair projection [2d] -> [d] */
} layer_w;

typedef struct {
    int d, ff, heads, layers, k, left, right, rel_max, in_ch, c1, c2, ncls, has_key, nf, f1, f2, naux;
    ring_t rK, rS, rI, rM, rC1, rX;                    /* rX: rate-2 layers' full-rate inputs and merged frames */
    ring_t rK8;                                        /* int8 attention's key / value rings (capK rounded up to 8) */
    int attn8;                                         /* dcws_set_attn8: channels opened from now on */
    int normW, normWarm, normU;
    double normRhi, normRlo, normQ, normQl, normMinRel, normMinAbs;
    const float *lnig, *lnib, *lnog, *lnob;
    lin c1x, c2x;                                      /* front-end convolutions as im2col products */
    lin proj, cls;                                     /* cls: ncls (+ key) outputs */
    layer_w *L;
    float *raw;                                        /* the blob's floats */
    void *allocs[512];
    int nallocs;
} dcws_model;

typedef struct {
    float *kT, *v;                                     /* keys transposed [d][2 capK]: a doubled ring, so any window
                                                          of <= capK keys is contiguous; values [capK][d], a single
                                                          ring (the attention steps back at the wrap) */
    float *x1, *q, *x2, *g;                            /* [capS][d] */
    long nA, nB, nC;
    int8_t *k8, *v8;                                   /* int8 attention (dcws_set_attn8; kT / v then NULL) */
    float *ksc, *vsc;
    int32_t *ksum;
    float *xf, *z;                                     /* rate 2: full-rate inputs, merged frames [capX][d] */
    long nfull, npair;
} layer_s;

typedef struct {
    const dcws_model *m;
    int mag_input;
    float *mag; long nm, nn; float level, gain;        /* normalisation: raw magnitudes ring [capM][nf] */
    float *sorted; int ns; long slo, shi;              /* the window [slo, shi)'s magnitudes, sorted ascending */
    float *in; long nin;                               /* normalised features ring [capI][in_ch * nf] */
    float *c1; long nc1, nfe;                          /* conv1 ring [capC1][c1 * f1] */
    layer_s *S;
    int ended;
    long nin_total, total;
    long emitted;                                      /* output frames released so far */
    float *olp, *okey, *oaux; long on, omax;           /* output cursor of the current call (oaux: naux - 1 per
                                                          frame: truncated start, truncated end, run together) */
} dcws_chan;

static ring_t mkring(uint32_t cap) { ring_t r = {cap, UINT64_C(0xFFFFFFFFFFFFFFFF) / cap + 1}; return r; }
#if defined(__SIZEOF_INT128__)
INLINE uint32_t rmod(ring_t r, long t) { return (uint32_t)(((__uint128_t)(r.M * (uint32_t)t) * r.cap) >> 64); }
#else   /* 32-bit targets: the same high word, exactly, from two 32 x 32 -> 64 products */
INLINE uint32_t rmod(ring_t r, long t) {
    const uint64_t lo = r.M * (uint32_t)t;
    return (uint32_t)(((lo >> 32) * r.cap + (((lo & 0xffffffffu) * r.cap) >> 32)) >> 32);
}
#endif
INLINE float *RG(float *ring, ring_t r, int w, long t) { return ring + (size_t)rmod(r, t) * w; }

/* ---------------- exp / sigmoid ---------------- */

/* 8-float vectors on every SIMD ISA: AVX2 natively; SSE and NEON as pairs of 128-bit registers (AArch32: no
 * FMA instruction for every op, no round-to-nearest conversion; done with the equivalents below). The AVX2 macros are
 * the intrinsics the kernel used before, in the same order: AVX2 results are unchanged. */
#if ISA_AVX2
typedef __m256 v8;
#define V8_LD(p) _mm256_loadu_ps(p)
#define V8_ST(p, a) _mm256_storeu_ps(p, a)
#define V8_SET(x) _mm256_set1_ps(x)
#define V8_BC(p) _mm256_broadcast_ss(p)
#define V8_ZERO() _mm256_setzero_ps()
#define V8_ADD(a, b) _mm256_add_ps(a, b)
#define V8_SUB(a, b) _mm256_sub_ps(a, b)
#define V8_MUL(a, b) _mm256_mul_ps(a, b)
#define V8_MIN(a, b) _mm256_min_ps(a, b)
#define V8_MAX(a, b) _mm256_max_ps(a, b)
#define V8_FMA(a, b, c) _mm256_fmadd_ps(a, b, c)       /* a b + c */
#define V8_FNMA(a, b, c) _mm256_fnmadd_ps(a, b, c)     /* c - a b */
#define V8_RCP(a) _mm256_rcp_ps(a)                     /* ~12 bits */
#define V8_RNDN(a) _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
/* y * 2^n for an integral float vector n (exponent field add) */
#define V8_LDEXP(y, n) _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)))
INLINE float v8_hsum(v8 a) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_movehdup_ps(h));
    return _mm_cvtss_f32(h);
}
#elif ISA_SSE || ISA_NEON
#if ISA_SSE
typedef __m128 v4;
#define V4_LD(p) _mm_loadu_ps(p)
#define V4_ST(p, a) _mm_storeu_ps(p, a)
#define V4_SET(x) _mm_set1_ps(x)
#define V4_ADD(a, b) _mm_add_ps(a, b)
#define V4_SUB(a, b) _mm_sub_ps(a, b)
#define V4_MUL(a, b) _mm_mul_ps(a, b)
#define V4_MIN(a, b) _mm_min_ps(a, b)
#define V4_MAX(a, b) _mm_max_ps(a, b)
#define V4_FMA(a, b, c) _mm_add_ps(_mm_mul_ps(a, b), c)
#define V4_FNMA(a, b, c) _mm_sub_ps(c, _mm_mul_ps(a, b))
#define V4_FMAS(acc, w, x) _mm_add_ps(acc, _mm_mul_ps(w, _mm_set1_ps(x)))   /* acc + w x (scalar x) */
#define V4_RCP(a) _mm_rcp_ps(a)
#define V4_RNDN(a) _mm_cvtepi32_ps(_mm_cvtps_epi32(a))   /* nearest (MXCSR default) */
#define V4_LDEXP(y, n) _mm_castsi128_ps(_mm_add_epi32(_mm_castps_si128(y), _mm_slli_epi32(_mm_cvtps_epi32(n), 23)))
INLINE float v4_hsum(v4 a) {
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
#else
typedef float32x4_t v4;
#define V4_LD(p) vld1q_f32(p)
#define V4_ST(p, a) vst1q_f32(p, a)
#define V4_SET(x) vdupq_n_f32(x)
#define V4_ADD(a, b) vaddq_f32(a, b)
#define V4_SUB(a, b) vsubq_f32(a, b)
#define V4_MUL(a, b) vmulq_f32(a, b)
#define V4_MIN(a, b) vminq_f32(a, b)
#define V4_MAX(a, b) vmaxq_f32(a, b)
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)
#define V4_FMA(a, b, c) vfmaq_f32(c, a, b)
#define V4_FNMA(a, b, c) vfmsq_f32(c, a, b)
#else
#define V4_FMA(a, b, c) vmlaq_f32(c, a, b)
#define V4_FNMA(a, b, c) vmlsq_f32(c, a, b)
#endif
#if defined(__aarch64__)
#define V4_FMAS(acc, w, x) vfmaq_n_f32(acc, w, x)
#define V4_RNDN(a) vcvtq_f32_s32(vcvtnq_s32_f32(a))
#define V4_LDEXP(y, n) vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(vcvtnq_s32_f32(n), 23)))
INLINE float v4_hsum(v4 a) { return vaddvq_f32(a); }
#else
#if defined(__ARM_FEATURE_FMA)
#define V4_FMAS(acc, w, x) vfmaq_f32(acc, w, vdupq_n_f32(x))
#else
#define V4_FMAS(acc, w, x) vmlaq_n_f32(acc, w, x)
#endif
/* n is integral when it reaches V4_LDEXP (rounded by V4_RNDN), so truncation converts it exactly */
INLINE v4 v4_rndn(v4 a) {
    const uint32x4_t neg = vcltq_f32(a, vdupq_n_f32(0.f));
    const v4 h = vbslq_f32(neg, vdupq_n_f32(-0.5f), vdupq_n_f32(0.5f));
    return vcvtq_f32_s32(vcvtq_s32_f32(vaddq_f32(a, h)));
}
#define V4_RNDN(a) v4_rndn(a)
#define V4_LDEXP(y, n) vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), vshlq_n_s32(vcvtq_s32_f32(n), 23)))
INLINE float v4_hsum(v4 a) {
    const float32x2_t h = vadd_f32(vget_low_f32(a), vget_high_f32(a));
    return vget_lane_f32(vpadd_f32(h, h), 0);
}
#endif
INLINE v4 v4_rcp(v4 a) { const v4 r = vrecpeq_f32(a); return vmulq_f32(r, vrecpsq_f32(a, r)); }   /* ~16 bits */
#define V4_RCP(a) v4_rcp(a)
#endif
typedef struct { v4 l, h; } v8;
INLINE v8 v8_mk(v4 l, v4 h) { v8 r; r.l = l; r.h = h; return r; }
#define V8_LD(p) v8_mk(V4_LD(p), V4_LD((p) + 4))
#define V8_ST(p, a) do { v8 v8_t_ = (a); V4_ST(p, v8_t_.l); V4_ST((p) + 4, v8_t_.h); } while (0)
#define V8_SET(x) v8_mk(V4_SET(x), V4_SET(x))
#define V8_BC(p) V8_SET(*(p))
#define V8_ZERO() V8_SET(0.f)
#define V8_OP2(name, OP) INLINE v8 name(v8 a, v8 b) { return v8_mk(OP(a.l, b.l), OP(a.h, b.h)); }
V8_OP2(v8_add, V4_ADD) V8_OP2(v8_sub, V4_SUB) V8_OP2(v8_mul, V4_MUL) V8_OP2(v8_min, V4_MIN) V8_OP2(v8_max, V4_MAX)
#define V8_ADD(a, b) v8_add(a, b)
#define V8_SUB(a, b) v8_sub(a, b)
#define V8_MUL(a, b) v8_mul(a, b)
#define V8_MIN(a, b) v8_min(a, b)
#define V8_MAX(a, b) v8_max(a, b)
INLINE v8 v8_fma(v8 a, v8 b, v8 c) { return v8_mk(V4_FMA(a.l, b.l, c.l), V4_FMA(a.h, b.h, c.h)); }
INLINE v8 v8_fnma(v8 a, v8 b, v8 c) { return v8_mk(V4_FNMA(a.l, b.l, c.l), V4_FNMA(a.h, b.h, c.h)); }
INLINE v8 v8_rcp(v8 a) { return v8_mk(V4_RCP(a.l), V4_RCP(a.h)); }
INLINE v8 v8_rndn(v8 a) { return v8_mk(V4_RNDN(a.l), V4_RNDN(a.h)); }
INLINE v8 v8_ldexp(v8 y, v8 n) { return v8_mk(V4_LDEXP(y.l, n.l), V4_LDEXP(y.h, n.h)); }
#define V8_FMA(a, b, c) v8_fma(a, b, c)
#define V8_FNMA(a, b, c) v8_fnma(a, b, c)
#define V8_RCP(a) v8_rcp(a)
#define V8_RNDN(a) v8_rndn(a)
#define V8_LDEXP(y, n) v8_ldexp(y, n)
INLINE float v8_hsum(v8 a) { return v4_hsum(V4_ADD(a.l, a.h)); }
#endif

/* ---------------- exp / sigmoid ---------------- */

#if ISA_V8
INLINE v8 vexp8(v8 x) {                                /* Cephes expf: ~1 ulp (as SDRIAK's window kernel) */
    x = V8_MIN(x, V8_SET(88.0f));
    x = V8_MAX(x, V8_SET(-87.33654f));
    const v8 n = V8_RNDN(V8_MUL(x, V8_SET(1.44269504088896341f)));
    x = V8_FNMA(n, V8_SET(0.693359375f), x);
    x = V8_FNMA(n, V8_SET(-2.12194440e-4f), x);
    v8 y = V8_SET(1.9875691500E-4f);
    y = V8_FMA(y, x, V8_SET(1.3981999507E-3f));
    y = V8_FMA(y, x, V8_SET(8.3334519073E-3f));
    y = V8_FMA(y, x, V8_SET(4.1665795894E-2f));
    y = V8_FMA(y, x, V8_SET(1.6666665459E-1f));
    y = V8_FMA(y, x, V8_SET(5.0000001201E-1f));
    y = V8_FMA(y, V8_MUL(x, x), V8_ADD(x, V8_SET(1.0f)));
    return V8_LDEXP(y, n);
}
INLINE v8 vsigm8(v8 x) {                               /* 1 / (1 + e^-x), the division as rcp + Newton */
    const v8 d = V8_ADD(V8_SET(1.0f), vexp8(V8_SUB(V8_ZERO(), x)));
    const v8 r = V8_RCP(d);
    return V8_MUL(r, V8_FNMA(d, r, V8_SET(2.0f)));
}
#endif

static inline float silu(float x) { return x / (1.f + expf(-x)); }
static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

static void silu_n(float *p, int n) {                   /* n a multiple of 8 on AVX2 */
    int i = 0;
#if ISA_V8
    for (; i + 8 <= n; i += 8) {
        const v8 v = V8_LD(p + i);
        V8_ST(p + i, V8_MUL(v, vsigm8(v)));
    }
#endif
    for (; i < n; i++) p[i] = silu(p[i]);
}

/* g = a * sigmoid(b) over n */
static void glu_n(const float *a, const float *b, float *g, int n) {
    int i = 0;
#if ISA_V8
    for (; i + 8 <= n; i += 8) V8_ST(g + i, V8_MUL(V8_LD(a + i), vsigm8(V8_LD(b + i))));
#endif
    for (; i < n; i++) g[i] = a[i] * sigm(b[i]);
}

/* s[j] = exp(s[j] - mx) over [0, n); returns the sum */
static float exp_sum(float *s, int n, float mx) {
    int j = 0;
    float z = 0.f;
#if ISA_V8
    v8 acc = V8_ZERO();
    const v8 m = V8_SET(mx);
    for (; j + 8 <= n; j += 8) {
        const v8 e = vexp8(V8_SUB(V8_LD(s + j), m));
        V8_ST(s + j, e);
        acc = V8_ADD(acc, e);
    }
    z = v8_hsum(acc);
#endif
    for (; j < n; j++) z += (s[j] = expf(s[j] - mx));
    return z;
}

/* ---------------- GEMM ---------------- */

#if ISA_AVX2
/* R rows x 16 NB columns from column j0: R * 2 NB accumulators */
INLINE void mk_avx2(const int R, const int NB, const float *X, int ldx, int k, const float *W, int np, const float *B,
                    float *Y, int ldy, int j0) {
    __m256 acc[6][8];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < 2 * NB; v++) acc[r][v] = _mm256_loadu_ps(B + j0 + 8 * v);
    const float *w = W + j0;
#pragma GCC unroll 4
    for (int kk = 0; kk < k; kk++, w += np) {
        __m256 wv[8];
        for (int v = 0; v < 2 * NB; v++) wv[v] = _mm256_loadu_ps(w + 8 * v);
        for (int r = 0; r < R; r++) {
            const __m256 x = _mm256_broadcast_ss(X + (size_t)r * ldx + kk);
            for (int v = 0; v < 2 * NB; v++) acc[r][v] = _mm256_fmadd_ps(x, wv[v], acc[r][v]);
        }
    }
    for (int r = 0; r < R; r++)
        for (int v = 0; v < 2 * NB; v++) _mm256_storeu_ps(Y + (size_t)r * ldy + j0 + 8 * v, acc[r][v]);
}

/* columns [j0, j1) of R rows */
INLINE void rows_avx2(const int R, const int NB, const float *X, int ldx, int k, const float *W, int np,
                      const float *B, float *Y, int ldy, int j0, int j1) {
    for (; j0 + 16 * NB <= j1; j0 += 16 * NB) mk_avx2(R, NB, X, ldx, k, W, np, B, Y, ldy, j0);
    for (; j0 < j1; j0 += 16) mk_avx2(R, 1, X, ldx, k, W, np, B, Y, ldy, j0);
}

#define ROWS_FN(R, NB) static void rows##R(const float *X, int ldx, int k, const float *W, int np, const float *B, \
                                           float *Y, int ldy, int j0, int j1) { rows_avx2(R, NB, X, ldx, k, W, np, B, Y, ldy, j0, j1); }
ROWS_FN(6, 1) ROWS_FN(5, 1) ROWS_FN(4, 1) ROWS_FN(3, 2) ROWS_FN(2, 2) ROWS_FN(1, 2)
#ifndef GEMM_PANEL
#define GEMM_PANEL 32      /* columns per weight panel: k x 32 floats stay in L1 across the row tiles */
#endif
#elif ISA_NEON || ISA_SSE
/* AArch64: 32 vector registers, 6 rows x 16 columns = 24 accumulators. AArch32 (32-bit Raspberry Pi OS, older
 * Android): 16 registers, 6 x 8 = 12. vfmaq_n_f32 exists only on AArch64; AArch32 fuses with vfmaq_f32 where the
 * FPU has VFPv4 (-mfpu=neon-vfpv4) and multiplies-adds unfused otherwise. One or two rows take twice the columns
 * (more independent chains without spilling). */
#if defined(__aarch64__)
#define NEON_NV 4
#else                                                   /* AArch32 and SSE: 16 vector registers */
#define NEON_NV 2
#endif
/* R rows x 4 NV columns from column j0: R * NV accumulators */
INLINE void mk_neon(const int R, const int NV, const float *X, int ldx, int k, const float *W, int np,
                    const float *B, float *Y, int ldy, int j0) {
    v4 acc[6][8];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < NV; v++) acc[r][v] = V4_LD(B + j0 + 4 * v);
    const float *w = W + j0;
    for (int kk = 0; kk < k; kk++, w += np) {
        v4 wv[8];
        for (int v = 0; v < NV; v++) wv[v] = V4_LD(w + 4 * v);
        for (int r = 0; r < R; r++) {
            const float x = X[(size_t)r * ldx + kk];
            for (int v = 0; v < NV; v++) acc[r][v] = V4_FMAS(acc[r][v], wv[v], x);
        }
    }
    for (int r = 0; r < R; r++)
        for (int v = 0; v < NV; v++) V4_ST(Y + (size_t)r * ldy + j0 + 4 * v, acc[r][v]);
}

/* columns [j0, j1) of R rows (j1 - j0 a multiple of 16: every layer's columns are padded to 16) */
INLINE void rows_neon(const int R, const int NV, const float *X, int ldx, int k, const float *W, int np,
                      const float *B, float *Y, int ldy, int j0, int j1) {
    for (; j0 + 4 * NV <= j1; j0 += 4 * NV) mk_neon(R, NV, X, ldx, k, W, np, B, Y, ldy, j0);
    for (; j0 < j1; j0 += 4) mk_neon(R, 1, X, ldx, k, W, np, B, Y, ldy, j0);
}

#define ROWS_FN(R, NV) static void rows##R(const float *X, int ldx, int k, const float *W, int np, const float *B, \
                                           float *Y, int ldy, int j0, int j1) { rows_neon(R, NV, X, ldx, k, W, np, B, Y, ldy, j0, j1); }
ROWS_FN(6, NEON_NV) ROWS_FN(5, NEON_NV) ROWS_FN(4, NEON_NV) ROWS_FN(3, NEON_NV)   /* 3 x 2 NV would spill */
ROWS_FN(2, 2 * NEON_NV) ROWS_FN(1, 2 * NEON_NV)
#ifndef GEMM_PANEL
#define GEMM_PANEL 32
#endif
#endif

/* ---------------- int8 GEMM (dcws_set_int8) ----------------
 * The matrix layers' weights per output channel, symmetric: q = round(w / s), s = max |w| / 127; each input row
 * (one frame's vector) quantised the same way when used, then an integer dot product and y = acc s_x s_w + b. The
 * reference is subnoise/quant.py (ModelConfig.fake_quant_act 8): the same rounding (to nearest, ties to even);
 * outputs agree to float rounding. Fast on AVX-VNNI (vpdpbusd: u8 x s8, the activations offset by 128 and the
 * column sums subtracted; or its AVX-512 VNNI form) and on ARMv8.2 dotprod (sdot, s8 x s8); portable C elsewhere (exact, not faster). */
static __thread int8_t *tls_q8;                        /* quantised rows [rows][kp] (+ 64 bytes slack) */
static __thread float *tls_q8s;                        /* row scales */
static __thread size_t tls_q8cap, tls_q8scap;           /* bytes of quantised rows, rows of scales */

static void q8_release(void) {
    free(tls_q8); free(tls_q8s);
    tls_q8 = NULL; tls_q8s = NULL; tls_q8cap = tls_q8scap = 0;
}

static int q8_rows(const float *X, int ldx, int rows, int k, int kp, int offset) {
    const size_t need = (size_t)rows * kp;
    if (need > tls_q8cap || (size_t)rows > tls_q8scap) {  /* (both: more rows of a narrower layer need more scales) */
        const size_t nq = need > tls_q8cap ? need : tls_q8cap, ns = (size_t)rows > tls_q8scap ? (size_t)rows : tls_q8scap;
        int8_t *q = realloc(tls_q8, nq + 64);
        if (q) tls_q8 = q;
        float *s = q ? realloc(tls_q8s, ns * sizeof(float) + 64) : NULL;
        if (s) tls_q8s = s;
        if (!q || !s) { q8_release(); return -1; }
        tls_q8cap = nq; tls_q8scap = ns;
    }
    for (int r = 0; r < rows; r++) {
        const float *x = X + (size_t)r * ldx;
        int8_t *q = tls_q8 + (size_t)r * kp;
        float amax = 0.f;
        for (int i = 0; i < k; i++) amax = fmaxf(amax, fabsf(x[i]));
        const float s = amax > 1e-12f ? amax / 127.f : 1e-12f / 127.f;
        tls_q8s[r] = s;
        for (int i = 0; i < k; i++) {
            float v = nearbyintf(x[i] / s);
            v = v > 127.f ? 127.f : v < -127.f ? -127.f : v;
            q[i] = (int8_t)((int)v + offset);          /* offset 128: u8 for vpdpbusd (stored as its bits) */
        }
        for (int i = k; i < kp; i++) q[i] = (int8_t)offset;
    }
    return 0;
}

#if (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))) && ISA_AVX2
#define Q8_OFFSET 128
/* the same u8 x s8 dot product: VEX (AVX-VNNI: Intel 12th gen, Zen 5) or EVEX at 256 bits (AVX-512 VNNI + VL: Intel
 * Cascade Lake / Ice Lake / Tiger Lake / Rocket Lake, AMD Zen 4) */
#ifdef __AVXVNNI__
#define Q8_DPBUSD _mm256_dpbusd_avx_epi32
#else
#define Q8_DPBUSD _mm256_dpbusd_epi32
#endif
/* R (1-6, a constant after inlining) rows x 16 columns from j0, named accumulators (GCC keeps an accumulator
 * array partly on the stack around vpdpbusd): per 4-k group two 32-byte weight loads, R x 2 vpdpbusd */
INLINE void q8_mk_vnni(const int R, const int8_t *Q, int kp, const lin *L, const float *sx, float *Y, int ldy, int j0) {
    const int np = L->np;
    const int8_t *w = L->wq + (size_t)j0 * 4;
    const int8_t *q0 = Q, *q1 = Q + kp, *q2 = Q + 2 * (size_t)kp, *q3 = Q + 3 * (size_t)kp, *q4 = Q + 4 * (size_t)kp,
                 *q5 = Q + 5 * (size_t)kp;
    __m256i a00 = _mm256_setzero_si256(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00,
            a31 = a00, a40 = a00, a41 = a00, a50 = a00, a51 = a00;
    for (int kk = 0; kk < kp; kk += 4, w += (size_t)np * 4) {
        const __m256i w0 = _mm256_loadu_si256((const __m256i *)w), w1 = _mm256_loadu_si256((const __m256i *)(w + 32));
        int32_t v;
        __m256i x;
#define Q8_ROW(n, qr, A0, A1) if (R > n) { memcpy(&v, (qr) + kk, 4); x = _mm256_set1_epi32(v); \
        A0 = Q8_DPBUSD(A0, x, w0); A1 = Q8_DPBUSD(A1, x, w1); }
        Q8_ROW(0, q0, a00, a01) Q8_ROW(1, q1, a10, a11) Q8_ROW(2, q2, a20, a21)
        Q8_ROW(3, q3, a30, a31) Q8_ROW(4, q4, a40, a41) Q8_ROW(5, q5, a50, a51)
#undef Q8_ROW
    }
    const __m256i acc[6][2] = {{a00, a01}, {a10, a11}, {a20, a21}, {a30, a31}, {a40, a41}, {a50, a51}};
    for (int v = 0; v < 2; v++) {                      /* y = (acc - 128 colsum) s_x s_w + b */
        const int j = j0 + 8 * v;
        const __m256i cs = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(L->wsum + j)), 7);
        const __m256 ws = _mm256_loadu_ps(L->ws + j), b = _mm256_loadu_ps(L->b + j);
        for (int r = 0; r < R; r++) {
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[r][v], cs));
            _mm256_storeu_ps(Y + (size_t)r * ldy + j, _mm256_fmadd_ps(f, _mm256_mul_ps(ws, _mm256_set1_ps(sx[r])), b));
        }
    }
}
#define Q8_MKN(R) static void q8_mk##R##_vnni(const int8_t *Q, int kp, const lin *L, const float *sx, float *Y, \
                                             int ldy, int j0) { q8_mk_vnni(R, Q, kp, L, sx, Y, ldy, j0); }
Q8_MKN(6) Q8_MKN(5) Q8_MKN(4) Q8_MKN(3) Q8_MKN(2) Q8_MKN(1)
static void q8_gemm_core(const int8_t *Q, int kp, int rows, const lin *L, const float *sx, float *Y, int ldy) {
    typedef void (*mk)(const int8_t *, int, const lin *, const float *, float *, int, int);
    static const mk tail[6] = {0, q8_mk1_vnni, q8_mk2_vnni, q8_mk3_vnni, q8_mk4_vnni, q8_mk5_vnni};
    const int np = L->np;
    int r = 0;
    for (; r + 6 <= rows; r += 6)
        for (int j0 = 0; j0 < np; j0 += 16)
            q8_mk6_vnni(Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
    if (r < rows)
        for (int j0 = 0; j0 < np; j0 += 16)
            tail[rows - r](Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
}
#define Q8_FAST 1
#elif ISA_NEON && defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_FEATURE_DOTPROD)
#define Q8_OFFSET 0
/* ARMv8.6 i8mm (smmla: a 2 x 8 by 8 x 2 int8 block into 2 x 2 int32; Cortex-A510 / A710 / X2 and later, Neoverse
 * V1 / N2): twice sdot's multiply-adds per instruction. Weights stay in the shared [kp/4][np][4] layout: two 4-k groups
 * zipped by 32-bit lanes give a column pair's 8 k. 2 or 4 rows x 16 columns from j0; a k tail of 4 (kp % 8 == 4)
 * multiplies the next 4 row bytes (the next row or the buffer's slack) by zero weights. Exact integer sums: the same
 * output as the sdot and portable C cores. */
INLINE void q8_mk_mmla(const int R, const int8_t *Q, int kp, const lin *L, const float *sx, float *Y, int ldy,
                       int j0) {
    const int np = L->np;
    const int8_t *w = L->wq + (size_t)j0 * 4;
    int32x4_t a[2][8];                                 /* [row pair][column pair] = (r c, r c+1, r+1 c, r+1 c+1) */
    for (int p = 0; p < R / 2; p++)
        for (int v = 0; v < 8; v++) a[p][v] = vdupq_n_s32(0);
    for (int kk = 0; kk < kp; kk += 8, w += (size_t)np * 8) {
        const int full = kk + 4 < kp;
        int8x16_t b[8];
        for (int g = 0; g < 4; g++) {                  /* columns j0 + 4g .. +3: group kk and group kk + 4 */
            const int32x4_t lo = vreinterpretq_s32_s8(vld1q_s8(w + 16 * g));
            const int32x4_t hi = full ? vreinterpretq_s32_s8(vld1q_s8(w + (size_t)np * 4 + 16 * g)) : vdupq_n_s32(0);
            b[2 * g] = vreinterpretq_s8_s32(vzip1q_s32(lo, hi));
            b[2 * g + 1] = vreinterpretq_s8_s32(vzip2q_s32(lo, hi));
        }
        for (int p = 0; p < R / 2; p++) {
            const int8x16_t x = vcombine_s8(vld1_s8(Q + (size_t)(2 * p) * kp + kk), vld1_s8(Q + (size_t)(2 * p + 1) * kp + kk));
            for (int v = 0; v < 8; v++) a[p][v] = vmmlaq_s32(a[p][v], x, b[v]);
        }
    }
    for (int g = 0; g < 4; g++) {
        const int j = j0 + 4 * g;
        const float32x4_t ws = vld1q_f32(L->ws + j), bb = vld1q_f32(L->b + j);
        for (int p = 0; p < R / 2; p++) {
            const int64x2_t c0 = vreinterpretq_s64_s32(a[p][2 * g]), c1 = vreinterpretq_s64_s32(a[p][2 * g + 1]);
            const int32x4_t r0 = vreinterpretq_s32_s64(vzip1q_s64(c0, c1)), r1 = vreinterpretq_s32_s64(vzip2q_s64(c0, c1));
            vst1q_f32(Y + (size_t)(2 * p) * ldy + j, vfmaq_f32(bb, vcvtq_f32_s32(r0), vmulq_n_f32(ws, sx[2 * p])));
            vst1q_f32(Y + (size_t)(2 * p + 1) * ldy + j, vfmaq_f32(bb, vcvtq_f32_s32(r1), vmulq_n_f32(ws, sx[2 * p + 1])));
        }
    }
}
/* one leftover row: sdot (i8mm cores have dotprod) */
INLINE void q8_mk_sdot1(const int8_t *Q, int kp, const lin *L, const float *sx, float *Y, int j0) {
    const int np = L->np;
    const int8_t *w = L->wq + (size_t)j0 * 4;
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int kk = 0; kk < kp; kk += 4, w += (size_t)np * 4) {
        int32_t xv;
        memcpy(&xv, Q + kk, 4);
        const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(xv));
        a0 = vdotq_s32(a0, vld1q_s8(w), x); a1 = vdotq_s32(a1, vld1q_s8(w + 16), x);
        a2 = vdotq_s32(a2, vld1q_s8(w + 32), x); a3 = vdotq_s32(a3, vld1q_s8(w + 48), x);
    }
    const int32x4_t acc[4] = {a0, a1, a2, a3};
    for (int v = 0; v < 4; v++) {
        const int j = j0 + 4 * v;
        vst1q_f32(Y + j, vfmaq_f32(vld1q_f32(L->b + j), vcvtq_f32_s32(acc[v]), vmulq_n_f32(vld1q_f32(L->ws + j), sx[0])));
    }
}
static void q8_gemm_core(const int8_t *Q, int kp, int rows, const lin *L, const float *sx, float *Y, int ldy) {
    const int np = L->np;
    int r = 0;
    for (; r + 4 <= rows; r += 4)
        for (int j0 = 0; j0 < np; j0 += 16)
            q8_mk_mmla(4, Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
    for (; r + 2 <= rows; r += 2)
        for (int j0 = 0; j0 < np; j0 += 16)
            q8_mk_mmla(2, Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
    for (; r < rows; r++)
        for (int j0 = 0; j0 < np; j0 += 16) q8_mk_sdot1(Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, j0);
}
#define Q8_FAST 1
#elif ISA_NEON && defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define Q8_OFFSET 0
/* R rows x 16 columns from j0: per 16 k (4 groups) one 16-byte load of each row, sdot by lane */
INLINE void q8_mk_sdot(const int R, const int8_t *Q, int kp, const lin *L, const float *sx, float *Y, int ldy,
                       int j0) {
    const int np = L->np;
    const int8_t *W = L->wq;
    int32x4_t a[4][4];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < 4; v++) a[r][v] = vdupq_n_s32(0);
    const int8_t *w = W + (size_t)j0 * 4;
    int kk = 0;
    for (; kk < kp; kk += 4, w += (size_t)np * 4) {
        const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16), w2 = vld1q_s8(w + 32), w3 = vld1q_s8(w + 48);
        for (int r = 0; r < R; r++) {
            int32_t xv;
            memcpy(&xv, Q + (size_t)r * kp + kk, 4);
            const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(xv));
            a[r][0] = vdotq_s32(a[r][0], w0, x); a[r][1] = vdotq_s32(a[r][1], w1, x);
            a[r][2] = vdotq_s32(a[r][2], w2, x); a[r][3] = vdotq_s32(a[r][3], w3, x);
        }
    }
    for (int v = 0; v < 4; v++) {
        const int j = j0 + 4 * v;
        const float32x4_t ws = vld1q_f32(L->ws + j), b = vld1q_f32(L->b + j);
        for (int r = 0; r < R; r++)
            vst1q_f32(Y + (size_t)r * ldy + j, vfmaq_f32(b, vcvtq_f32_s32(a[r][v]), vmulq_n_f32(ws, sx[r])));
    }
}
static void q8_gemm_core(const int8_t *Q, int kp, int rows, const lin *L, const float *sx, float *Y, int ldy) {
    const int np = L->np;
    int r = 0;
    for (; r + 4 <= rows; r += 4)
        for (int j0 = 0; j0 < np; j0 += 16)
            q8_mk_sdot(4, Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
    for (; r < rows; r++)
        for (int j0 = 0; j0 < np; j0 += 16) q8_mk_sdot(1, Q + (size_t)r * kp, kp, L, sx + r, Y + (size_t)r * ldy, ldy, j0);
}
#define Q8_FAST 1
#else
#define Q8_OFFSET 0
static void q8_gemm_core(const int8_t *Q, int kp, int rows, const lin *L, const float *sx, float *Y, int ldy) {
    const int np = L->np;                              /* portable C: one row's int32 sums, then the scaling */
    int32_t acc[4096];
    for (int r = 0; r < rows; r++) {
        const int8_t *x = Q + (size_t)r * kp;
        for (int j0 = 0; j0 < np; j0 += 4096) {
            const int j1 = j0 + 4096 < np ? j0 + 4096 : np;
            for (int j = j0; j < j1; j++) acc[j - j0] = 0;
            for (int kk = 0; kk < kp; kk += 4) {
                const int8_t *w = L->wq + (size_t)kk * np;
                for (int j = j0; j < j1; j++)
                    acc[j - j0] += x[kk] * w[4 * j] + x[kk + 1] * w[4 * j + 1] + x[kk + 2] * w[4 * j + 2] +
                                   x[kk + 3] * w[4 * j + 3];
            }
            float *y = Y + (size_t)r * ldy;
            for (int j = j0; j < j1; j++) y[j] = (float)acc[j - j0] * (sx[r] * L->ws[j]) + L->b[j];
        }
    }
}
#define Q8_FAST 0
#endif

static int gemm_q8(const lin *L, const float *X, int ldx, int rows, float *Y, int ldy) {
    if (q8_rows(X, ldx, rows, L->k, L->kp, Q8_OFFSET)) return -1;
    q8_gemm_core(tls_q8, L->kp, rows, L, tls_q8s, Y, ldy);
    return 0;
}

static void gemm(const lin *L, const float *X, int ldx, int rows, float *Y, int ldy) {
    if (L->q8 && gemm_q8(L, X, ldx, rows, Y, ldy) == 0) return;   /* (out of memory: the float path) */
    const int k = L->k, np = L->np;
    const float *W = L->wt, *B = L->b;
    int r = 0;
#if ISA_V8
    typedef void (*rk)(const float *, int, int, const float *, int, const float *, float *, int, int, int);
    static const rk tail[6] = {0, rows1, rows2, rows3, rows4, rows5};
    for (int j0 = 0; j0 < np; j0 += GEMM_PANEL) {
        const int j1 = j0 + GEMM_PANEL < np ? j0 + GEMM_PANEL : np;
        for (r = 0; r + 6 <= rows; r += 6) rows6(X + (size_t)r * ldx, ldx, k, W, np, B, Y + (size_t)r * ldy, ldy, j0, j1);
        if (r < rows) tail[rows - r](X + (size_t)r * ldx, ldx, k, W, np, B, Y + (size_t)r * ldy, ldy, j0, j1);
    }
    return;
#endif
    for (; r < rows; r++) {                            /* portable C */
        const float *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        for (int j = 0; j < np; j++) y[j] = B[j];
        for (int kk = 0; kk < k; kk++) {
            const float xv = x[kk], *w = W + (size_t)kk * np;
            for (int j = 0; j < np; j++) y[j] += xv * w[j];
        }
    }
}

/* ---------------- attention ---------------- */

/* Portable: one head of one query over n contiguous keys (kT rows of stride ks; sc preset to the bias), softmax,
 * values (rows of stride ldv; a single ring: row vwrap continues at V - K ldv, K the ring's rows). */
static void attn_head(const float *q, const float *kT, int ks, const float *V, int ldv, int vwrap, int K, int dh,
                      int n, float *sc, float *out) {
    for (int i = 0; i < dh; i++) {
        const float qi = q[i], *kr = kT + (size_t)i * ks;
        for (int j = 0; j < n; j++) sc[j] += qi * kr[j];
    }
    float mx = sc[0];
    for (int j = 1; j < n; j++) mx = sc[j] > mx ? sc[j] : mx;
    const float iz = 1.f / exp_sum(sc, n, mx);
    float acc[256];
    for (int i = 0; i < dh; i++) acc[i] = 0.f;
    for (int j = 0; j < n; j++) {
        const float p = sc[j], *v = V + ((long)j - (j >= vwrap ? K : 0)) * ldv;
        for (int i = 0; i < dh; i++) acc[i] += p * v[i];
    }
    for (int i = 0; i < dh; i++) out[i] = acc[i] * iz;
}

#if ISA_V8
/* R consecutive queries of one head (NV = head dim / 8) over their common window of nU keys (nUp = nU rounded
 * up to 16; keys beyond nU are read but masked). Row r: valid keys [va[r], vb[r]), bias brow[r][j] there.
 * qs [R][dh] scaled; sc [R][nUp] scratch; out rows of stride ldo. */
INLINE void attn_blk(const int R, const int NV, const float *qs, const float *kT, int ks, const float *V, int ldv,
                     int vwrap, int K, int nU, int nUp, float *sc, const int *va, const int *vb, const float *const *brow, float *out,
                     int ldo) {
    const int dh = 8 * NV;
    for (int jb = 0; jb < nUp; jb += 16) {
        v8 a0[6], a1[6];
        for (int r = 0; r < R; r++) a0[r] = a1[r] = V8_ZERO();
        for (int i = 0; i < dh; i++) {
            const float *kr = kT + (size_t)i * ks + jb;
            const v8 k0 = V8_LD(kr), k1 = V8_LD(kr + 8);
            for (int r = 0; r < R; r++) {
                const v8 q = V8_BC(qs + r * dh + i);
                a0[r] = V8_FMA(q, k0, a0[r]);
                a1[r] = V8_FMA(q, k1, a1[r]);
            }
        }
        for (int r = 0; r < R; r++) {
            V8_ST(sc + (size_t)r * nUp + jb, a0[r]);
            V8_ST(sc + (size_t)r * nUp + jb + 8, a1[r]);
        }
    }
    float inv[6];
    for (int r = 0; r < R; r++) {
        float *s = sc + (size_t)r * nUp;
        const float *b = brow[r];
        const int a = va[r], e = vb[r];
        float mx = -3e38f;
        for (int j = a; j < e; j++) {
            s[j] += b[j];
            mx = s[j] > mx ? s[j] : mx;
        }
        inv[r] = 1.f / exp_sum(s + a, e - a, mx);
        for (int j = 0; j < a; j++) s[j] = 0.f;
        for (int j = e; j < nU; j++) s[j] = 0.f;
    }
    v8 o[6][4];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < NV; v++) o[r][v] = V8_ZERO();
    const float *vp = V;
    for (int j = 0; j < nU; j++, vp += ldv) {
        if (j == vwrap) vp -= (size_t)K * ldv;        /* values: a single ring */
        v8 vv[4];
        for (int v = 0; v < NV; v++) vv[v] = V8_LD(vp + 8 * v);
        for (int r = 0; r < R; r++) {
            const v8 p = V8_BC(sc + (size_t)r * nUp + j);
            for (int v = 0; v < NV; v++) o[r][v] = V8_FMA(p, vv[v], o[r][v]);
        }
    }
    for (int r = 0; r < R; r++) {
        const v8 s = V8_SET(inv[r]);
        for (int v = 0; v < NV; v++) V8_ST(out + (size_t)r * ldo + 8 * v, V8_MUL(o[r][v], s));
    }
}

typedef void (*attn_fn)(const float *, const float *, int, const float *, int, int, int, int, int, float *,
                        const int *, const int *, const float *const *, float *, int);
#define ATTN_INST(R, NV) \
    static void attn_##R##_##NV(const float *qs, const float *kT, int ks, const float *V, int ldv, int vwrap, int K, \
                                int nU, int nUp, float *sc, const int *va, const int *vb, const float *const *b, \
                                float *o, int ldo) { \
        attn_blk(R, NV, qs, kT, ks, V, ldv, vwrap, K, nU, nUp, sc, va, vb, b, o, ldo); }
ATTN_INST(1, 2) ATTN_INST(2, 2) ATTN_INST(3, 2) ATTN_INST(4, 2) ATTN_INST(5, 2) ATTN_INST(6, 2)
ATTN_INST(1, 3) ATTN_INST(2, 3) ATTN_INST(3, 3) ATTN_INST(4, 3)
ATTN_INST(1, 4) ATTN_INST(2, 4) ATTN_INST(3, 4)
static const attn_fn ATTN[5][7] = {
    {0}, {0},
    {0, attn_1_2, attn_2_2, attn_3_2, attn_4_2, attn_5_2, attn_6_2},
    {0, attn_1_3, attn_2_3, attn_3_3, attn_4_3, 0, 0},
    {0, attn_1_4, attn_2_4, attn_3_4, 0, 0, 0},
};
#if ISA_SSE || (ISA_NEON && !defined(__aarch64__))
static const int ATTN_RMAX[5] = {0, 0, 3, 2, 1};      /* 16 128-bit registers: fewer queries per block */
#else
static const int ATTN_RMAX[5] = {0, 0, 6, 4, 3};
#endif
#endif

/* ---------------- int8 attention (dcws_set_attn8) ----------------
 * subnoise/quant.attn_int8 in integers. Keys and values are quantised once, when a frame is written (each head's key
 * and value vector symmetric int8 with one scale), queries per head when used. Scores: the integer dot product of
 * q8 and k8 times both scales (+ the relative bias), softmax in float. Output: the probabilities times the value
 * scales, per query row to u8 (the row's max -> 255), their integer dot product with the int8 values, rescaled.
 * Rings (rK8: capacity a multiple of 8, so a frame's slot mod 4 is the frame's mod 4; KS = 2 capK8 + 16 slots, doubled
 * so a window is contiguous): k8 [heads][dh / 4][KS][4], ksc / ksum / vsc [heads][KS] (key scale, key sum: the u8
 * offset's correction, value scale), v8 [heads][KS / 4][dh][4] (groups of 4 consecutive frames). A block's window
 * starts at a multiple of 4 frames and spans a multiple of 8; the extra keys get probability 0. */
static float quant127(const float *x, int n, int8_t *q) {
    float amax = 0.f;
    for (int i = 0; i < n; i++) amax = fmaxf(amax, fabsf(x[i]));
    const float s = amax > 1e-12f ? amax / 127.f : 1e-12f / 127.f;
    for (int i = 0; i < n; i++) {
        float v = nearbyintf(x[i] / s);
        q[i] = (int8_t)(v > 127.f ? 127.f : v < -127.f ? -127.f : v);
    }
    return s;
}

#if Q8_FAST && ISA_AVX2
#define A8_VNNI 1
#elif Q8_FAST && ISA_NEON
#define A8_SDOT 1
#endif

/* R queries (q8 [R][dh], +Q8_OFFSET; qsc: their scales x 1 / sqrt(dh)) of one head over n8 keys from a window start
 * (k8 .. vsc already at it); valid keys of row r [va[r], vb[r]), bias brow[r][j]. sc [R][n8], p8 [R][n8] scratch. */
INLINE void attn8_blk(const int R, const int NV, const int8_t *q8, const float *qsc, const int8_t *k8, int KS,
                      const float *ksc, const int32_t *ksum, const int8_t *v8, const float *vsc, int n8, const int *va,
                      const int *vb, const float *const *brow, float *sc, uint8_t *p8, float *out, int ldo) {
    const int dh = 8 * NV, G4 = 2 * NV;
    (void)G4;
#if A8_VNNI
    for (int jb = 0; jb < n8; jb += 8) {
        __m256i a[6];
        for (int r = 0; r < R; r++) a[r] = _mm256_setzero_si256();
        for (int g = 0; g < G4; g++) {
            const __m256i kv = _mm256_loadu_si256((const __m256i *)(k8 + ((size_t)g * KS + jb) * 4));
            for (int r = 0; r < R; r++) {
                int32_t qv;
                memcpy(&qv, q8 + r * dh + 4 * g, 4);
                a[r] = Q8_DPBUSD(a[r], _mm256_set1_epi32(qv), kv);
            }
        }
        const __m256i corr = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(ksum + jb)), 7);
        for (int r = 0; r < R; r++)
            _mm256_storeu_si256((__m256i *)(sc + (size_t)r * n8 + jb), _mm256_sub_epi32(a[r], corr));
    }
#elif A8_SDOT
    for (int jb = 0; jb < n8; jb += 8) {
        int32x4_t a0[6], a1[6];
        for (int r = 0; r < R; r++) a0[r] = a1[r] = vdupq_n_s32(0);
        for (int g = 0; g < G4; g++) {
            const int8_t *kr = k8 + ((size_t)g * KS + jb) * 4;
            const int8x16_t k0 = vld1q_s8(kr), k1 = vld1q_s8(kr + 16);
            for (int r = 0; r < R; r++) {
                int32_t qv;
                memcpy(&qv, q8 + r * dh + 4 * g, 4);
                const int8x16_t qb = vreinterpretq_s8_s32(vdupq_n_s32(qv));
                a0[r] = vdotq_s32(a0[r], k0, qb);
                a1[r] = vdotq_s32(a1[r], k1, qb);
            }
        }
        for (int r = 0; r < R; r++) {
            vst1q_s32((int32_t *)(void *)(sc + (size_t)r * n8 + jb), a0[r]);
            vst1q_s32((int32_t *)(void *)(sc + (size_t)r * n8 + jb + 4), a1[r]);
        }
    }
    (void)ksum;
#else
    for (int r = 0; r < R; r++)
        for (int j = 0; j < n8; j++) {
            int32_t acc = 0;
            for (int i = 0; i < dh; i++) acc += (int32_t)q8[r * dh + i] * k8[((size_t)(i / 4) * KS + j) * 4 + (i & 3)];
            acc -= Q8_OFFSET * ksum[j];
            memcpy(sc + (size_t)r * n8 + j, &acc, 4);
        }
#endif
    /* (the integer scores, stored in sc's words, scaled here: the same float code on every ISA) */
    float osc[6];
    for (int r = 0; r < R; r++) {
        float *s = sc + (size_t)r * n8;
        uint8_t *p = p8 + (size_t)r * n8;
        const float *b = brow[r];
        const int a = va[r], e = vb[r];
        float mx = -3e38f;
        for (int j = a; j < e; j++) {
            int32_t iv;
            memcpy(&iv, s + j, 4);
            s[j] = (float)iv * ksc[j] * qsc[r] + b[j];
            mx = s[j] > mx ? s[j] : mx;
        }
        const float z = exp_sum(s + a, e - a, mx);
        float pm = 0.f;
        for (int j = a; j < e; j++) {
            s[j] *= vsc[j];
            pm = s[j] > pm ? s[j] : pm;
        }
        const float ps = pm > 1e-30f ? pm / 255.f : 1e-30f / 255.f, ip = 1.f / ps;
        for (int j = 0; j < a; j++) p[j] = 0;
        for (int j = a; j < e; j++) {
            const int u = (int)nearbyintf(s[j] * ip);
            p[j] = (uint8_t)(u > 255 ? 255 : u);
        }
        for (int j = e; j < n8; j++) p[j] = 0;
        osc[r] = ps / z;
    }
#if A8_VNNI
    __m256i o[6][4];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < NV; v++) o[r][v] = _mm256_setzero_si256();
    for (int G = 0; G < n8 / 4; G++) {
        __m256i vv[4];
        for (int v = 0; v < NV; v++) vv[v] = _mm256_loadu_si256((const __m256i *)(v8 + ((size_t)G * dh + 8 * v) * 4));
        for (int r = 0; r < R; r++) {
            int32_t pv;
            memcpy(&pv, p8 + (size_t)r * n8 + 4 * G, 4);
            const __m256i pb = _mm256_set1_epi32(pv);
            for (int v = 0; v < NV; v++) o[r][v] = Q8_DPBUSD(o[r][v], pb, vv[v]);
        }
    }
    for (int r = 0; r < R; r++) {
        const __m256 s = _mm256_set1_ps(osc[r]);
        for (int v = 0; v < NV; v++)
            _mm256_storeu_ps(out + (size_t)r * ldo + 8 * v, _mm256_mul_ps(_mm256_cvtepi32_ps(o[r][v]), s));
    }
#elif A8_SDOT
    /* sdot is s8 x s8: the probabilities as p - 128, corrected by 128 x the window's value sums */
    int32x4_t o[6][8], vs[8];
    const int8x16_t ones = vdupq_n_s8(1);
    for (int v = 0; v < G4; v++) vs[v] = vdupq_n_s32(0);
    for (int G = 0; G < n8 / 4; G++)
        for (int v = 0; v < G4; v++) vs[v] = vdotq_s32(vs[v], vld1q_s8(v8 + ((size_t)G * dh + 4 * v) * 4), ones);
    for (int r = 0; r < R; r++)
        for (int v = 0; v < G4; v++) o[r][v] = vshlq_n_s32(vs[v], 7);
    for (int G = 0; G < n8 / 4; G++) {
        int8x16_t vv[8];
        for (int v = 0; v < G4; v++) vv[v] = vld1q_s8(v8 + ((size_t)G * dh + 4 * v) * 4);
        for (int r = 0; r < R; r++) {
            uint32_t pv;
            memcpy(&pv, p8 + (size_t)r * n8 + 4 * G, 4);
            const int8x16_t pb = vreinterpretq_s8_u32(vdupq_n_u32(pv ^ 0x80808080u));
            for (int v = 0; v < G4; v++) o[r][v] = vdotq_s32(o[r][v], vv[v], pb);
        }
    }
    for (int r = 0; r < R; r++) {
        const float32x4_t s = vdupq_n_f32(osc[r]);
        for (int v = 0; v < G4; v++) vst1q_f32(out + (size_t)r * ldo + 4 * v, vmulq_f32(vcvtq_f32_s32(o[r][v]), s));
    }
#else
    for (int r = 0; r < R; r++) {
        int32_t acc[32] = {0};
        const uint8_t *p = p8 + (size_t)r * n8;
        for (int G = 0; G < n8 / 4; G++)
            for (int i = 0; i < dh; i++)
                for (int c = 0; c < 4; c++) acc[i] += (int32_t)p[4 * G + c] * v8[((size_t)G * dh + i) * 4 + c];
        for (int i = 0; i < dh; i++) out[(size_t)r * ldo + i] = (float)acc[i] * osc[r];
    }
#endif
}

typedef void (*attn8_fn)(const int8_t *, const float *, const int8_t *, int, const float *, const int32_t *,
                         const int8_t *, const float *, int, const int *, const int *, const float *const *, float *,
                         uint8_t *, float *, int);
#define ATTN8_INST(R, NV) \
    static void attn8_##R##_##NV(const int8_t *q8, const float *qsc, const int8_t *k8, int KS, const float *ksc, \
                                 const int32_t *ksum, const int8_t *v8, const float *vsc, int n8, const int *va, \
                                 const int *vb, const float *const *b, float *sc, uint8_t *p8, float *o, int ldo) { \
        attn8_blk(R, NV, q8, qsc, k8, KS, ksc, ksum, v8, vsc, n8, va, vb, b, sc, p8, o, ldo); }
ATTN8_INST(1, 2) ATTN8_INST(2, 2) ATTN8_INST(3, 2) ATTN8_INST(4, 2) ATTN8_INST(5, 2) ATTN8_INST(6, 2)
ATTN8_INST(1, 3) ATTN8_INST(2, 3) ATTN8_INST(3, 3) ATTN8_INST(4, 3)
ATTN8_INST(1, 4) ATTN8_INST(2, 4) ATTN8_INST(3, 4)
static const attn8_fn ATTN8[5][7] = {
    {0}, {0},
    {0, attn8_1_2, attn8_2_2, attn8_3_2, attn8_4_2, attn8_5_2, attn8_6_2},
    {0, attn8_1_3, attn8_2_3, attn8_3_3, attn8_4_3, 0, 0},
    {0, attn8_1_4, attn8_2_4, attn8_3_4, 0, 0, 0},
};
static const int ATTN8_RMAX[5] = {0, 0, 6, 4, 3};

static void ln_rows(const float *X, int ldx, float *Y, int ldy, int rows, int n, const float *g, const float *b) {
    for (int r = 0; r < rows; r++) {
        const float *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        float m = 0.f, v = 0.f;
        for (int i = 0; i < n; i++) m += x[i];
        m /= n;
        for (int i = 0; i < n; i++) { float e = x[i] - m; v += e * e; }
        float rs = 1.f / sqrtf(v / n + 1e-5f);
        for (int i = 0; i < n; i++) y[i] = (x[i] - m) * rs * g[i] + b[i];
    }
}

/* ---------------- workspace ---------------- */

typedef struct {
    int rows_max;
    float *P, *X, *N, *H, *O, *A;                    /* [rows][wide] */
    int wide;
    float *sc, *qs, *btmp, *col, *coly;
    uint8_t *p8;                                       /* int8 attention's probabilities [6][capK8 + 32] */
    int *seg;                                          /* per channel: rows in this stage */
    long *tt;                                          /* per row: frame index */
    int *cc;                                           /* per row: channel */
} work;

static void work_free(work *w);

static int work_init(work *w, const dcws_model *m, int nch) {
    memset(w, 0, sizeof *w);
    w->rows_max = nch * MAXP + 8;
    int wide = 3 * m->d;
    if (m->ff > wide) wide = m->ff;
    if (m->cls.np > wide) wide = m->cls.np;
    if (m->c2x.np > wide) wide = m->c2x.np;
    w->wide = wide;
    size_t sz = (size_t)w->rows_max * wide;
    w->P = malloc(sz * sizeof(float)); w->X = malloc(sz * sizeof(float)); w->N = malloc(sz * sizeof(float));
    w->H = malloc(sz * sizeof(float)); w->O = malloc(sz * sizeof(float)); w->A = malloc(sz * sizeof(float));
    w->sc = malloc((size_t)6 * (m->rK.cap + 32) * sizeof(float));
    w->qs = malloc((size_t)6 * m->d * sizeof(float));
    w->btmp = malloc((size_t)6 * (m->rK.cap + 32) * sizeof(float));
    w->p8 = malloc((size_t)6 * (m->rK8.cap + 32));
    int kc = m->c1x.k > m->c2x.k ? m->c1x.k : m->c2x.k, nc = m->c1x.np > m->c2x.np ? m->c1x.np : m->c2x.np;
    w->col = malloc((size_t)(MAXP + 8) * kc * sizeof(float));
    w->coly = malloc((size_t)(MAXP + 8) * nc * sizeof(float));
    w->seg = malloc((size_t)nch * sizeof(int));
    w->tt = malloc((size_t)w->rows_max * sizeof(long));
    w->cc = malloc((size_t)w->rows_max * sizeof(int));
    return w->P && w->X && w->N && w->H && w->O && w->A && w->sc && w->qs && w->btmp && w->p8 && w->col && w->coly &&
           w->seg && w->tt && w->cc;
}

static void work_free(work *w) {
    free(w->P); free(w->X); free(w->N); free(w->H); free(w->O); free(w->A); free(w->sc); free(w->qs);
    free(w->btmp); free(w->p8); free(w->col); free(w->coly); free(w->seg); free(w->tt); free(w->cc);
    memset(w, 0, sizeof *w);
}

/* the calling thread's workspace, grown to the largest (model shape, channels) it has seen */
static __thread work tls_work;
static __thread int tls_nch, tls_key[8];

/* every size work_init derives from the model (a model of another shape on this thread re-initialises) */
static void work_key(const dcws_model *m, int *k) {
    int v[8] = {m->d, m->ff, (int)m->rK.cap, m->cls.np, m->c1x.k, m->c1x.np, m->c2x.k, m->c2x.np};
    memcpy(k, v, sizeof v);
}

static work *workspace(const dcws_model *m, int nch) {
    work *w = &tls_work;
    int key[8];
    work_key(m, key);
    if (w->P && nch <= tls_nch && !memcmp(key, tls_key, sizeof key))
        return w;
    const int n = w->P && !memcmp(key, tls_key, sizeof key) && tls_nch > nch ? tls_nch : nch;
    work_free(w);
    if (!work_init(w, m, n)) { work_free(w); tls_nch = 0; return NULL; }
    tls_nch = n;
    memcpy(tls_key, key, sizeof key);
    return w;
}

DCWS_API void dcws_release_workspace(void) {
    work_free(&tls_work); tls_nch = 0;
    q8_release();
}

/* ---------------- running normalisation ---------------- */

static int lower_bound(const float *v, int n, float x) {   /* branchless: the first index with v[i] >= x */
    const float *b = v;
    while (n > 1) {
        const int half = n >> 1;
        b = b[half - 1] < x ? b + half : b;
        n -= half;
    }
    return (int)(b - v) + (n == 1 && *b < x);
}

/* the sorted window follows [lo, hi) (both never decrease): insert the new frames' bins, erase the old ones' */
static void window_to(dcws_chan *c, long lo, long hi) {
    const dcws_model *m = c->m;
    const int nf = m->nf;
    if (lo >= c->shi) { c->ns = 0; c->slo = c->shi = lo; }
    for (; c->slo < lo; c->slo++) {                    /* erase first: the window never exceeds hi - lo frames */
        const float *x = RG(c->mag, m->rM, nf, c->slo);
        for (int f = 0; f < nf; f++) {
            const int i = lower_bound(c->sorted, c->ns, x[f]);   /* an equal value: any instance will do */
            memmove(c->sorted + i, c->sorted + i + 1, sizeof(float) * (c->ns - i - 1));
            c->ns--;
        }
    }
    for (; c->shi < hi; c->shi++) {
        const float *x = RG(c->mag, m->rM, nf, c->shi);
        for (int f = 0; f < nf; f++) {
            const int i = lower_bound(c->sorted, c->ns, x[f]);
            memmove(c->sorted + i + 1, c->sorted + i, sizeof(float) * (c->ns - i));
            c->sorted[i] = x[f];
            c->ns++;
        }
    }
}

static void norm_step(dcws_chan *c) {
    const dcws_model *m = c->m;
    int nf = m->nf, wi = m->in_ch * nf;
    while (c->nn < c->nm) {
        long t = c->nn;
        if (!(c->nm >= (t + 1 > m->normWarm ? t + 1 : m->normWarm) || c->ended)) break;
        if (t % m->normU == 0) {
            long hi = t + 1 > m->normWarm ? t + 1 : m->normWarm;
            if (hi > c->nm) hi = c->nm;                /* only when ended: hi = min(T, ...) */
            long lo = hi - m->normW > 0 ? hi - m->normW : 0;
            window_to(c, lo, hi);
            const int n = c->ns;
            const double vmax = c->sorted[n - 1];
            double vhi = c->sorted[(int)floor(m->normQ * (n - 1))];
            double vlo = c->sorted[(int)floor(m->normQl * (n - 1))];
            double lev = vhi / m->normRhi;
            if (vmax * m->normMinRel > lev) lev = vmax * m->normMinRel;
            if (m->normMinAbs > lev) lev = m->normMinAbs;
            double fl = vlo / m->normRlo;
            if (m->normMinAbs > fl) fl = m->normMinAbs;
            c->level = (float)lev;
            c->gain = logf(c->level / (float)fl);
        }
        const float *x = RG(c->mag, m->rM, nf, t);
        float *o = RG(c->in, m->rI, wi, c->nin);
        for (int f = 0; f < nf; f++) {
            o[f] = log1pf(x[f] / c->level);
            for (int ch = 1; ch < m->in_ch; ch++) o[ch * nf + f] = c->gain;
        }
        c->nin++;
        c->nn++;
    }
}

/* ---------------- front end: two im2col products ---------------- */

/* im2col copies 2-3 floats at a time (conv 2: c1 x 3 runs per output frame); GCC would turn each run into a library
 * memmove call (~5 % of a 16-channel push at d96): keep the loops */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-loop-distribute-patterns")))
#endif
static int front_step(dcws_chan *c, float *Z, int ldz, work *w) {
    const dcws_model *m = c->m;
    const int wi = m->in_ch * m->nf, w1 = m->c1 * m->f1, all_in = c->ended && c->nin == c->nin_total;
    /* conv 1 (3x3, stride 2 in time and frequency): output frame o reads input frames 2o-1 .. 2o+1 */
    int n1 = 0;
    for (long o = c->nc1; o < c->nfe + MAXP + 2 && ((c->nin >= 2 * o + 2) || (all_in && o < c->total)); o++) n1++;
    if (n1) {
        const int k1 = m->c1x.k;
        for (int r = 0; r < n1; r++) {
            const long o = c->nc1 + r;
            float *col = w->col + (size_t)r * k1;
            for (int kt = 0; kt < 3; kt++) {
                const long ti = 2 * o - 1 + kt;
                const int in = ti >= 0 && ti < c->nin;
                const float *x = in ? RG(c->in, m->rI, wi, ti) : NULL;
                for (int ic = 0; ic < m->in_ch; ic++)
                    for (int f = 0; f < m->nf; f++) col[(ic * 3 + kt) * m->nf + f] = in ? x[ic * m->nf + f] : 0.f;
            }
        }
        gemm(&m->c1x, w->col, k1, n1, w->coly, m->c1x.np);
        for (int r = 0; r < n1; r++) {
            const float *y = w->coly + (size_t)r * m->c1x.np;
            float *dst = RG(c->c1, m->rC1, w1, c->nc1 + r);
            for (int i = 0; i < w1; i++) dst[i] = y[i] > 0.f ? y[i] : 0.f;
        }
        c->nc1 += n1;
    }
    /* conv 2 (3x3, stride 1 in time, 2 in frequency): output frame o reads conv 1 frames o-1 .. o+1 */
    int n2 = 0;
    for (long o = c->nfe; n2 < MAXP && o < c->nc1 && (c->nc1 >= o + 2 || (all_in && c->nc1 >= c->total)); o++) n2++;
    if (n2) {
        const int k2 = m->c2x.k;
        for (int r = 0; r < n2; r++) {
            const long o = c->nfe + r;
            float *col = w->col + (size_t)r * k2;
            for (int kt = 0; kt < 3; kt++) {
                const long tc = o - 1 + kt;
                const int in = tc >= 0 && tc < c->nc1;
                const float *x = in ? RG(c->c1, m->rC1, w1, tc) : NULL;
                for (int ic = 0; ic < m->c1; ic++)
                    for (int f = 0; f < m->f1; f++) col[(ic * 3 + kt) * m->f1 + f] = in ? x[ic * m->f1 + f] : 0.f;
            }
        }
        gemm(&m->c2x, w->col, k2, n2, Z, ldz);
        const int w2 = m->c2 * m->f2;
        for (int r = 0; r < n2; r++) {
            float *z = Z + (size_t)r * ldz;
            for (int i = 0; i < w2; i++) z[i] = z[i] > 0.f ? z[i] : 0.f;
        }
        c->nfe += n2;
    }
    return n2;
}

/* x += 0.5 FFN(x) over rows (in place in X) */
static void ffn_half_rows(const dcws_model *m, work *w, float *X, int rows, const float *g, const float *b,
                          const lin *fa, const lin *fb) {
    int ld = w->wide;
    ln_rows(X, ld, w->N, ld, rows, m->d, g, b);
    gemm(fa, w->N, ld, rows, w->H, ld);
    for (int r = 0; r < rows; r++) silu_n(w->H + (size_t)r * ld, m->ff);
    gemm(fb, w->H, ld, rows, w->O, ld);
    for (int r = 0; r < rows; r++) {
        float *x = X + (size_t)r * ld;
        const float *o = w->O + (size_t)r * ld;
        for (int i = 0; i < m->d; i++) x[i] += 0.5f * o[i];
    }
}

/* int8 attention: frame t's key and value (this layer's qkv row) into the int8 rings, both copies */
static void kv8_write(const dcws_model *m, layer_s *s, long t, const float *k, const float *v) {
    const int H = m->heads, dh = m->d / H, G4 = dh / 4, K8 = (int)m->rK8.cap, KS = 2 * K8 + 16;
    const int slot = (int)rmod(m->rK8, t);
    int8_t kq[32], vq[32];
    for (int h = 0; h < H; h++) {
        const float sk = quant127(k + h * dh, dh, kq), sv = quant127(v + h * dh, dh, vq);
        int32_t sum = 0;
        for (int i = 0; i < dh; i++) sum += kq[i];
        for (int c = 0; c < 2; c++) {
            const int sl = slot + c * K8;
            for (int i = 0; i < dh; i++) {
                s->k8[((size_t)(h * G4 + i / 4) * KS + sl) * 4 + (i & 3)] = kq[i];
                s->v8[((size_t)(h * (KS / 4) + sl / 4) * dh + i) * 4 + (sl & 3)] = vq[i];
            }
            s->ksc[(size_t)h * KS + sl] = sk;
            s->ksum[(size_t)h * KS + sl] = sum;
            s->vsc[(size_t)h * KS + sl] = sv;
        }
    }
}

/* the int8 attention of frames t0 .. t0 + cnt - 1 (attention_frames' blocks; windows widened to whole groups) */
static void attention_frames8(const dcws_model *m, const layer_w *L, layer_s *s, long t0, long cnt, float *att, int ld,
                              work *w) {
    const int d = m->d, H = m->heads, dh = d / H, NV = dh / 8, G4 = dh / 4, K = (int)m->rK.cap;
    const int K8 = (int)m->rK8.cap, KS = 2 * K8 + 16, Rm = ATTN8_RMAX[NV];
    const float scale = 1.f / sqrtf((float)dh);
    const int bias_inplace = m->rel_max >= L->left && m->rel_max >= L->right;
    int8_t q8[6 * 32];
    float qsc[6];
    for (long tb = t0; tb < t0 + cnt; tb += Rm) {
        const int Rb = (int)(t0 + cnt - tb < Rm ? t0 + cnt - tb : Rm);
        long lo[6], hi[6];
        for (int r = 0; r < Rb; r++) {
            const long t = tb + r;
            lo[r] = t - L->left > 0 ? t - L->left : 0;
            hi[r] = t + L->right < s->nA - 1 ? t + L->right : s->nA - 1;
        }
        int base = (int)rmod(m->rK8, lo[0]);
        const int off = base & 3;
        base -= off;
        const long LO = lo[0] - off, HI = hi[Rb - 1];
        const int n8 = (int)((HI - LO + 1 + 7) & ~7L);
        int va[6], vb[6];
        for (int r = 0; r < Rb; r++) { va[r] = (int)(lo[r] - LO); vb[r] = (int)(hi[r] - LO + 1); }
        for (int h = 0; h < H; h++) {
            const float *rel = L->rel + h * (2 * m->rel_max + 1) + m->rel_max;
            const float *brow[6];
            for (int r = 0; r < Rb; r++) {
                const long t = tb + r;
                const float *q = RG(s->q, m->rS, d, t) + h * dh;
                qsc[r] = quant127(q, dh, q8 + r * dh) * scale;
                for (int i = 0; i < dh; i++) q8[r * dh + i] = (int8_t)(q8[r * dh + i] + Q8_OFFSET);
                if (bias_inplace) {
                    brow[r] = rel + (LO - t);                  /* brow[r][j] = rel[(LO + j) - t] */
                } else {
                    float *bt = w->btmp + (size_t)r * (K + 32);
                    for (int j = va[r]; j < vb[r]; j++) {
                        long o = LO + j - t;
                        o = o > m->rel_max ? m->rel_max : o < -m->rel_max ? -m->rel_max : o;
                        bt[j] = rel[o];
                    }
                    brow[r] = bt;
                }
            }
            const size_t hk = (size_t)h * KS + base;
            ATTN8[NV][Rb](q8, qsc, s->k8 + ((size_t)h * G4 * KS + base) * 4, KS, s->ksc + hk, s->ksum + hk,
                          s->v8 + ((size_t)h * (KS / 4) + base / 4) * dh * 4, s->vsc + hk, n8, va, vb, brow, w->sc,
                          w->p8, att + (tb - t0) * (long)ld + h * dh, ld);
        }
    }
}

/* attention of frames t0 .. t0 + cnt - 1 of one channel's layer -> rows of att (stride ld) */
static void attention_frames(const dcws_model *m, const layer_w *L, layer_s *s, long t0, long cnt, float *att, int ld,
                             work *w) {
    if (s->k8) { attention_frames8(m, L, s, t0, cnt, att, ld, w); return; }
    const int d = m->d, dh = d / m->heads, K = (int)m->rK.cap;
    const float scale = 1.f / sqrtf((float)dh);
#if ISA_V8
    const int NV = dh / 8;
    if (dh % 8 == 0 && NV >= 2 && NV <= 4) {
        const int Rm = ATTN_RMAX[NV];
        const int bias_inplace = m->rel_max >= L->left && m->rel_max >= L->right;
        for (long tb = t0; tb < t0 + cnt; tb += Rm) {
            const int Rb = (int)(t0 + cnt - tb < Rm ? t0 + cnt - tb : Rm);
            long lo[6], hi[6];
            for (int r = 0; r < Rb; r++) {
                const long t = tb + r;
                lo[r] = t - L->left > 0 ? t - L->left : 0;
                hi[r] = t + L->right < s->nA - 1 ? t + L->right : s->nA - 1;
            }
            const long LO = lo[0], HI = hi[Rb - 1];
            const int nU = (int)(HI - LO + 1), nUp = (nU + 15) & ~15, base = (int)rmod(m->rK, LO);
            int va[6], vb[6];
            for (int r = 0; r < Rb; r++) { va[r] = (int)(lo[r] - LO); vb[r] = (int)(hi[r] - LO + 1); }
            for (int h = 0; h < m->heads; h++) {
                const float *rel = L->rel + h * (2 * m->rel_max + 1) + m->rel_max;
                const float *brow[6];
                for (int r = 0; r < Rb; r++) {
                    const long t = tb + r;
                    const float *q = RG(s->q, m->rS, d, t) + h * dh;
                    for (int i = 0; i < dh; i++) w->qs[r * dh + i] = q[i] * scale;
                    if (bias_inplace) {
                        brow[r] = rel + (LO - t);              /* brow[r][j] = rel[(LO + j) - t] */
                    } else {
                        float *bt = w->btmp + (size_t)r * (K + 32);
                        for (int j = va[r]; j < vb[r]; j++) {
                            long off = LO + j - t;
                            off = off > m->rel_max ? m->rel_max : off < -m->rel_max ? -m->rel_max : off;
                            bt[j] = rel[off];
                        }
                        brow[r] = bt;
                    }
                }
                ATTN[NV][Rb](w->qs, s->kT + (size_t)h * dh * 2 * K + base, 2 * K, s->v + (size_t)base * d + h * dh, d,
                             K - base, K, nU, nUp, w->sc, va, vb, brow, att + (tb - t0) * (long)ld + h * dh, ld);
            }
        }
        return;
    }
#endif
    for (long t = t0; t < t0 + cnt; t++) {
        const long lo = t - L->left > 0 ? t - L->left : 0;
        const long hi = t + L->right < s->nA - 1 ? t + L->right : s->nA - 1;
        const int base = (int)rmod(m->rK, lo), nk = (int)(hi - lo + 1);
        const float *q = RG(s->q, m->rS, d, t);
        float *o = att + (t - t0) * (long)ld;
        for (int h = 0; h < m->heads; h++) {
            const float *rel = L->rel + h * (2 * m->rel_max + 1) + m->rel_max;
            for (int j = 0; j < nk; j++) {
                long off = lo + j - t;
                off = off > m->rel_max ? m->rel_max : off < -m->rel_max ? -m->rel_max : off;
                w->sc[j] = rel[off];
            }
            for (int i = 0; i < dh; i++) w->qs[i] = q[h * dh + i] * scale;
            attn_head(w->qs, s->kT + (size_t)h * dh * 2 * K + base, 2 * K, s->v + (size_t)base * d + h * dh, d,
                      K - base, K, dh, nk, w->sc, o + h * dh);
        }
    }
}

/* one pass over all channels: returns 1 if anything was computed */
static int pass(dcws_chan **ch, int n, work *w) {
    const dcws_model *m = ch[0]->m;
    const int d = m->d, ld = w->wide, K2 = m->k / 2;
    int prog = 0, rows = 0;
    /* normalisation + front end -> P rows (layer 0 input) */
    for (int c = 0; c < n; c++) {
        if (ch[c]->mag_input) norm_step(ch[c]);
        int k = front_step(ch[c], w->X + (size_t)rows * ld, ld, w);
        w->seg[c] = k;
        rows += k;
    }
    if (rows) {
        prog = 1;
        gemm(&m->proj, w->X, ld, rows, w->N, ld);
        ln_rows(w->N, ld, w->P, ld, rows, d, m->lnig, m->lnib);
    }
    for (int l = 0; l < m->layers; l++) {
        const layer_w *L = &m->L[l];
        if (L->rate == 2) {     /* full-rate rows -> merged pairs (a last odd frame pairs with zeros) */
            int r = 0, mr = 0;
            for (int c = 0; c < n; c++) {
                dcws_chan *cc = ch[c];
                layer_s *s = &cc->S[l];
                const int cnt = w->seg[c];
                int np = 0;
                for (int i = 0; i < cnt; i++, r++) {
                    memcpy(RG(s->xf, m->rX, d, s->nfull), w->P + (size_t)r * ld, d * sizeof(float));
                    s->nfull++;
                    if (s->nfull & 1) continue;
                    float *cat = w->X + (size_t)(mr + np) * ld;
                    memcpy(cat, RG(s->xf, m->rX, d, s->nfull - 2), d * sizeof(float));
                    memcpy(cat + d, RG(s->xf, m->rX, d, s->nfull - 1), d * sizeof(float));
                    np++;
                }
                if (cc->ended && s->nfull == cc->total && (s->nfull & 1) && (s->npair + np) * 2 < s->nfull) {
                    float *cat = w->X + (size_t)(mr + np) * ld;
                    memcpy(cat, RG(s->xf, m->rX, d, s->nfull - 1), d * sizeof(float));
                    memset(cat + d, 0, d * sizeof(float));
                    np++;
                }
                w->seg[c] = np;
                mr += np;
            }
            rows = mr;
            if (rows) {
                prog = 1;
                gemm(&L->dn, w->X, ld, rows, w->P, ld);
                int q = 0;
                for (int c = 0; c < n; c++) {
                    layer_s *s = &ch[c]->S[l];
                    for (int i = 0; i < w->seg[c]; i++, q++)
                        memcpy(RG(s->z, m->rX, d, s->npair + i), w->P + (size_t)q * ld, d * sizeof(float));
                    s->npair += w->seg[c];
                }
            }
        }
        const long right = L->right;
        /* A: x1 = x + FFN1 / 2; q, k, v of LN(x1) */
        if (rows) {
            memcpy(w->A, w->P, (size_t)rows * ld * sizeof(float));
            ffn_half_rows(m, w, w->A, rows, L->ln1g, L->ln1b, &L->f1a, &L->f1b);
            ln_rows(w->A, ld, w->N, ld, rows, d, L->lnag, L->lnab);
            gemm(&L->qkv, w->N, ld, rows, w->H, ld);
            int r = 0;
            const int K = (int)m->rK.cap;
            for (int c = 0; c < n; c++) {
                layer_s *s = &ch[c]->S[l];
                const int cnt = w->seg[c];
                int idx[MAXP];
                for (int i = 0; i < cnt; i++) {
                    const long t = s->nA + i;
                    const float *qkv = w->H + (size_t)(r + i) * ld;
                    memcpy(RG(s->x1, m->rS, d, t), w->A + (size_t)(r + i) * ld, d * sizeof(float));
                    memcpy(RG(s->q, m->rS, d, t), qkv, d * sizeof(float));
                    if (s->k8) { kv8_write(m, s, t, qkv + d, qkv + 2 * d); continue; }
                    idx[i] = (int)rmod(m->rK, t);
                    memcpy(s->v + (size_t)idx[i] * d, qkv + 2 * d, d * sizeof(float));
                }
                /* keys transposed: per dimension a run of the segment's frames (contiguous but for one wrap) */
                for (int i2 = 0; !s->k8 && i2 < d; i2++) {
                    float *row = s->kT + (size_t)i2 * 2 * K;
                    const float *src = w->H + (size_t)r * ld + d + i2;
                    for (int i = 0; i < cnt; i++, src += ld) row[idx[i]] = row[idx[i] + K] = *src;
                }
                s->nA += cnt;
                r += cnt;
            }
        }
        /* B: banded attention with relative bias; x2 = x1 + attention; GLU of LN(x2) */
        int rb = 0;
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            layer_s *s = &cc->S[l];
            const long tot = L->rate == 2 ? (cc->total + 1) / 2 : cc->total;
            long lim = (cc->ended && s->nA >= tot) ? tot : s->nA - right;
            long cnt = lim - s->nB;
            if (cnt > MAXP) cnt = MAXP;
            if (cnt <= 0) continue;
            attention_frames(m, L, s, s->nB, cnt, w->A + (size_t)rb * ld, ld, w);
            for (long i = 0; i < cnt; i++, rb++) {
                w->cc[rb] = c;
                w->tt[rb] = s->nB + i;
            }
            s->nB += cnt;
        }
        if (rb) {
            prog = 1;
            gemm(&L->wo, w->A, ld, rb, w->O, ld);
            for (int r = 0; r < rb; r++) {
                layer_s *s = &ch[w->cc[r]]->S[l];
                const float *x1 = RG(s->x1, m->rS, d, w->tt[r]);
                float *x2 = w->X + (size_t)r * ld;
                const float *o = w->O + (size_t)r * ld;
                for (int i = 0; i < d; i++) x2[i] = x1[i] + o[i];
            }
            ln_rows(w->X, ld, w->N, ld, rb, d, L->lncg, L->lncb);
            gemm(&L->pi, w->N, ld, rb, w->H, ld);
            for (int r = 0; r < rb; r++) {
                layer_s *s = &ch[w->cc[r]]->S[l];
                long t = w->tt[r];
                memcpy(RG(s->x2, m->rS, d, t), w->X + (size_t)r * ld, d * sizeof(float));
                const float *p = w->H + (size_t)r * ld;
                glu_n(p, p + d, RG(s->g, m->rS, d, t), d);
            }
        }
        /* C: depthwise conv + SiLU, pointwise, + x2; FFN2 / 2; final LN -> next P */
        int rc = 0;
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            layer_s *s = &cc->S[l];
            const long tot = L->rate == 2 ? (cc->total + 1) / 2 : cc->total;
            long lim = (cc->ended && s->nB >= tot) ? tot : s->nB - K2;
            long cnt = lim - s->nC;
            if (cnt > MAXP / L->rate) cnt = MAXP / L->rate;  /* rate 2: at most MAXP full-rate rows out */
            if (cnt < 0) cnt = 0;
            for (long i = 0; i < cnt; i++, rc++) {
                long t = s->nC + i;
                float *y = w->A + (size_t)rc * ld;
                memcpy(y, L->bdw, d * sizeof(float));
                for (int j = 0; j < m->k; j++) {
                    long u = t - K2 + j;
                    if (u < 0 || u >= s->nB) continue;
                    const float *g = RG(s->g, m->rS, d, u), *wj = L->wdw_t + (size_t)j * d;
                    for (int i2 = 0; i2 < d; i2++) y[i2] += wj[i2] * g[i2];
                }
                silu_n(y, d);
                w->cc[rc] = c;
                w->tt[rc] = t;
            }
            s->nC += cnt;
            w->seg[c] = (int)cnt;
        }
        rows = rc;
        if (rc) {
            prog = 1;
            gemm(&L->po, w->A, ld, rc, w->O, ld);
            for (int r = 0; r < rc; r++) {
                const float *x2 = RG(ch[w->cc[r]]->S[l].x2, m->rS, d, w->tt[r]);
                float *x = w->X + (size_t)r * ld;
                const float *o = w->O + (size_t)r * ld;
                for (int i = 0; i < d; i++) x[i] = x2[i] + o[i];
            }
            ffn_half_rows(m, w, w->X, rc, L->ln2g, L->ln2b, &L->f2a, &L->f2b);
            ln_rows(w->X, ld, w->P, ld, rc, d, L->lnfg, L->lnfb);
            if (L->rate == 2) {     /* the change y - z added to both full-rate frames of each pair */
                int o = 0;
                for (int c = 0; c < n; c++) w->seg[c] = 0;
                for (int r = 0; r < rc; r++) {
                    layer_s *s = &ch[w->cc[r]]->S[l];
                    const long t = w->tt[r];
                    const float *y = w->P + (size_t)r * ld, *z = RG(s->z, m->rX, d, t);
                    for (long u = 2 * t; u < 2 * t + 2 && u < s->nfull; u++, o++) {
                        const float *xf = RG(s->xf, m->rX, d, u);
                        float *x = w->X + (size_t)o * ld;
                        for (int i = 0; i < d; i++) x[i] = xf[i] + (y[i] - z[i]);
                        w->seg[w->cc[r]]++;
                    }
                }
                for (int r = 0; r < o; r++) memcpy(w->P + (size_t)r * ld, w->X + (size_t)r * ld, d * sizeof(float));
                rows = o;
            }
        }
    }
    /* output head */
    if (rows) {
        ln_rows(w->P, ld, w->N, ld, rows, d, m->lnog, m->lnob);
        gemm(&m->cls, w->N, ld, rows, w->H, ld);
        int r = 0;
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            for (int i = 0; i < w->seg[c]; i++, r++) {
                const float *lg = w->H + (size_t)r * ld;
                float mx = lg[0];
                for (int j = 1; j < m->ncls; j++) mx = lg[j] > mx ? lg[j] : mx;
                float s = 0.f;
                for (int j = 0; j < m->ncls; j++) s += expf(lg[j] - mx);
                float lse = mx + logf(s);
                if (cc->on < cc->omax) {                 /* always true: capacity is checked before a call */
                    if (cc->olp)
                        for (int j = 0; j < m->ncls; j++) cc->olp[cc->on * m->ncls + j] = lg[j] - lse;
                    if (cc->okey) cc->okey[cc->on] = m->has_key ? lg[m->ncls] : 0.f;
                    if (cc->oaux)
                        for (int j = 1; j < m->naux; j++) cc->oaux[cc->on * (m->naux - 1) + j - 1] = lg[m->ncls + j];
                    cc->on++;
                }
                cc->emitted++;
            }
        }
    }
    return prog;
}

/* ---------------- loading ---------------- */

static void *mtrack(dcws_model *m, size_t sz) {
    void *p = calloc(1, sz);
    if (p && m->nallocs < 512) m->allocs[m->nallocs++] = p;
    return p;
}

static void make_lin(dcws_model *m, lin *L, const float *w, const float *b, int nout, int k, int pad_to) {
    L->k = k;
    L->n = nout;
    L->np = (nout + pad_to - 1) / pad_to * pad_to;
    L->wt = mtrack(m, (size_t)k * L->np * sizeof(float));
    L->b = mtrack(m, (size_t)L->np * sizeof(float));
    for (int o = 0; o < nout; o++) {
        for (int i = 0; i < k; i++) L->wt[(size_t)i * L->np + o] = w[(size_t)o * k + i];
        L->b[o] = b ? b[o] : 0.f;
    }
}

/* A 3x3 convolution (stride 2 in frequency, zero padding 1) on the rows [cin][3 time taps][fin] -> [cout][fout]
 * as one product: W [cout * fout][cin * 3 * fin], bias per output channel. */
static void make_conv_lin(dcws_model *m, lin *L, const float *w, const float *b, int cout, int cin, int fin, int fout) {
    const int k = cin * 3 * fin, n = cout * fout;
    float *W = calloc((size_t)n * k, sizeof(float)), *B = calloc(n, sizeof(float));
    for (int oc = 0; oc < cout; oc++)
        for (int fo = 0; fo < fout; fo++) {
            B[oc * fout + fo] = b[oc];
            for (int ic = 0; ic < cin; ic++)
                for (int kt = 0; kt < 3; kt++)
                    for (int fi = 0; fi < fin; fi++) {
                        const int kf = fi - 2 * fo + 1;
                        if (kf < 0 || kf > 2) continue;
                        W[(size_t)(oc * fout + fo) * k + (ic * 3 + kt) * fin + fi] = w[((oc * cin + ic) * 3 + kt) * 3 + kf];
                    }
        }
    make_lin(m, L, W, B, n, k, 16);
    free(W);
    free(B);
}

DCWS_API void dcws_free(dcws_model *m) {
    if (!m) return;
    for (int i = 0; i < m->nallocs; i++) free(m->allocs[i]);
    free(m->raw);
    free(m->L);
    free(m);
}

/* int8 weights of one matrix layer (per output channel, symmetric) in the [kp / 4][np][4] layout */
static int lin_q8(dcws_model *m, lin *L) {
    if (L->wq) { L->q8 = 1; return 0; }
    const int k = L->k, np = L->np, kp = (k + 3) / 4 * 4;
    L->kp = kp;
    L->wq = mtrack(m, (size_t)kp * np + 64);
    L->ws = mtrack(m, (size_t)np * sizeof(float));
    L->wsum = mtrack(m, (size_t)np * sizeof(int32_t));
    if (!L->wq || !L->ws || !L->wsum) return -1;
    for (int j = 0; j < np; j++) {
        float amax = 0.f;
        for (int i = 0; i < k; i++) amax = fmaxf(amax, fabsf(L->wt[(size_t)i * np + j]));
        const float s = amax > 1e-12f ? amax / 127.f : 1e-12f / 127.f;
        int32_t sum = 0;
        for (int i = 0; i < k; i++) {
            float v = nearbyintf(L->wt[(size_t)i * np + j] / s);
            v = v > 127.f ? 127.f : v < -127.f ? -127.f : v;
            L->wq[(size_t)(i / 4) * np * 4 + (size_t)j * 4 + i % 4] = (int8_t)v;
            sum += (int32_t)v;
        }
        L->ws[j] = s;
        L->wsum[j] = sum;
    }
    L->q8 = 1;
    return 0;
}

/* int8 matrix layers on (1) or off (0): the conformer's feed-forward, attention projections, pointwise convolutions,
 * the input projection and the classifier (subnoise/quant.py's set; the front end's convolutions, attention
 * products and depthwise convolution stay float). Call before opening channels / between calls (not concurrently
 * with a push on the model). 0 ok, -1 out of memory. dcws_int8_fast(): 1 when this build has a fast int8 product
 * (AVX-VNNI or ARMv8.2 dotprod), 0 when int8 runs in portable C (exact, but slower than the float path). */
DCWS_API int dcws_set_int8(dcws_model *m, int on) {
    lin *ls[16];
    int n = 0, rc = 0;
    ls[n++] = &m->proj; ls[n++] = &m->cls;
    for (int i = 0; i < m->layers; i++) {
        layer_w *L = &m->L[i];
        lin *all[] = {&L->f1a, &L->f1b, &L->f2a, &L->f2b, &L->qkv, &L->wo, &L->pi, &L->po, &L->dn};
        for (int j = 0; j < 9; j++) {
            lin *x = all[j];
            if (!x->wt) continue;
            if (on) rc |= lin_q8(m, x); else x->q8 = 0;
        }
    }
    for (int j = 0; j < n; j++) {
        if (on) rc |= lin_q8(m, ls[j]); else ls[j]->q8 = 0;
    }
    return rc ? -1 : 0;
}

DCWS_API int dcws_int8_fast(void) { return Q8_FAST; }

/* int8 attention products (subnoise/quant.attn_int8) on (1) or off (0) for channels opened FROM NOW ON (a channel keeps
 * the mode it was opened with: its key / value rings are int8 or float). Independent of dcws_set_int8. Head widths
 * 16, 24 or 32 only. 0 ok, -3 not supported for this model's head width. */
DCWS_API int dcws_set_attn8(dcws_model *m, int on) {
    const int dh = m->d / m->heads;
    if (on && (dh % 8 || dh < 16 || dh > 32)) return -3;
    m->attn8 = on ? 1 : 0;
    return 0;
}

DCWS_API dcws_model *dcws_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *raw = malloc(sz > 0 ? sz : 1);
    if (!raw || fread(raw, 1, sz, f) != (size_t)sz) { fclose(f); free(raw); return NULL; }
    fclose(f);
    int32_t ver, h[16];
    if (sz < 72 || memcmp(raw, "DCWS", 4)) { free(raw); return NULL; }
    memcpy(&ver, raw + 4, 4);
    memcpy(h, raw + 8, 64);
    if (ver != 2 || h[0] <= 0 || h[0] > 1024 || h[0] % 16 || h[2] <= 0 || h[0] % h[2] || h[0] / h[2] > 256 ||
        h[4] % 2 == 0) {
        free(raw);
        return NULL;
    }
    dcws_model *m = calloc(1, sizeof *m);
    m->d = h[0]; m->ff = h[1]; m->heads = h[2]; m->layers = h[3]; m->k = h[4]; m->left = h[5]; m->right = h[6];
    m->rel_max = h[7]; m->in_ch = h[8]; m->c1 = h[9]; m->c2 = h[10]; m->ncls = h[11];
    m->naux = h[12];                                   /* auxiliary logits: 0, 1 (key-down) or 4 (+ truncated start, */
    m->has_key = m->naux > 0;                          /* truncated end, run together) */
    m->nf = h[13];
    m->f1 = (m->nf - 1) / 2 + 1;
    m->f2 = (m->f1 - 1) / 2 + 1;
    size_t nfl = (sz - 72) / 4;
    m->raw = malloc(nfl * sizeof(float) + 16);
    const char *p = raw + 72, *end = raw + sz;
    float *dst = m->raw;
    int bad = 0;
#define TAKE(ptr, cnt) do { int32_t n_ = -1; if (!bad && p + 4 <= end) { memcpy(&n_, p, 4); p += 4; } \
        if (bad || n_ != (cnt) || p + 4 * (size_t)n_ > end) { bad = 1; (ptr) = NULL; } \
        else { memcpy(dst, p, 4 * (size_t)n_); (ptr) = dst; dst += n_; p += 4 * (size_t)n_; } } while (0)
    int d = m->d, ff = m->ff, R2 = 2 * m->rel_max + 1;
    const float *wc1, *bc1, *wc2, *bc2, *wp, *bp, *wcls, *bcls, *wkey = NULL, *bkey = NULL, *nrm = NULL;
    m->L = calloc(m->layers, sizeof(layer_w));
    TAKE(wc1, m->c1 * m->in_ch * 9); TAKE(bc1, m->c1);
    TAKE(wc2, m->c2 * m->c1 * 9); TAKE(bc2, m->c2);
    TAKE(wp, d * m->c2 * m->f2); TAKE(bp, d); TAKE(m->lnig, d); TAKE(m->lnib, d);
    struct { const float *f1g, *f1b, *f1w1, *f1b1, *f1w2, *f1b2, *ag, *ab, *wqkv, *bqkv, *wo, *bo, *rel,
             *cg, *cb, *wpi, *bpi, *wdw, *bdw, *wpo, *bpo, *f2g, *f2b, *f2w1, *f2b1, *f2w2, *f2b2, *fg, *fb; } t;
    for (int l = 0; l < m->layers; l++) {
        const float *rt = NULL, *wdn = NULL, *bdn = NULL;
        int rate = 1;
        if (h[15]) {                                       /* multirate: the layer's rate (+ pair projection) */
            TAKE(rt, 1);
            if (bad) break;
            rate = (int)rt[0];
            if (rate != 1 && rate != 2) { bad = 1; break; }
            if (rate == 2) { TAKE(wdn, 2 * d * d); TAKE(bdn, d); }
        }
        TAKE(t.f1g, d); TAKE(t.f1b, d); TAKE(t.f1w1, ff * d); TAKE(t.f1b1, ff); TAKE(t.f1w2, d * ff); TAKE(t.f1b2, d);
        TAKE(t.ag, d); TAKE(t.ab, d); TAKE(t.wqkv, 3 * d * d); TAKE(t.bqkv, 3 * d); TAKE(t.wo, d * d); TAKE(t.bo, d);
        TAKE(t.rel, m->heads * R2);
        TAKE(t.cg, d); TAKE(t.cb, d); TAKE(t.wpi, 2 * d * d); TAKE(t.bpi, 2 * d); TAKE(t.wdw, d * m->k); TAKE(t.bdw, d);
        TAKE(t.wpo, d * d); TAKE(t.bpo, d);
        TAKE(t.f2g, d); TAKE(t.f2b, d); TAKE(t.f2w1, ff * d); TAKE(t.f2b1, ff); TAKE(t.f2w2, d * ff); TAKE(t.f2b2, d);
        TAKE(t.fg, d); TAKE(t.fb, d);
        if (bad) break;
        layer_w *L = &m->L[l];
        L->rate = rate;
        L->left = (m->left + rate - 1) / rate;
        L->right = (m->right + rate - 1) / rate;
        if (rate == 2) make_lin(m, &L->dn, wdn, bdn, d, 2 * d, 16);
        L->ln1g = t.f1g; L->ln1b = t.f1b; L->ln2g = t.f2g; L->ln2b = t.f2b;
        make_lin(m, &L->f1a, t.f1w1, t.f1b1, ff, d, 16); make_lin(m, &L->f1b, t.f1w2, t.f1b2, d, ff, 16);
        make_lin(m, &L->f2a, t.f2w1, t.f2b1, ff, d, 16); make_lin(m, &L->f2b, t.f2w2, t.f2b2, d, ff, 16);
        make_lin(m, &L->qkv, t.wqkv, t.bqkv, 3 * d, d, 16); make_lin(m, &L->wo, t.wo, t.bo, d, d, 16);
        make_lin(m, &L->pi, t.wpi, t.bpi, 2 * d, d, 16); make_lin(m, &L->po, t.wpo, t.bpo, d, d, 16);
        L->lnag = t.ag; L->lnab = t.ab; L->lncg = t.cg; L->lncb = t.cb; L->lnfg = t.fg; L->lnfb = t.fb;
        L->rel = t.rel;
        L->wdw_t = mtrack(m, (size_t)m->k * d * sizeof(float));
        for (int i = 0; i < d; i++)
            for (int j = 0; j < m->k; j++) L->wdw_t[(size_t)j * d + i] = t.wdw[i * m->k + j];
        L->bdw = (float *)t.bdw;
    }
    TAKE(m->lnog, d); TAKE(m->lnob, d); TAKE(wcls, m->ncls * d); TAKE(bcls, m->ncls);
    if (m->has_key) { TAKE(wkey, d * m->naux); TAKE(bkey, m->naux); }
    if (h[14]) TAKE(nrm, 8);
#undef TAKE
    free(raw);
    if (bad || p != end) { dcws_free(m); return NULL; }
    make_conv_lin(m, &m->c1x, wc1, bc1, m->c1, m->in_ch, m->nf, m->f1);
    make_conv_lin(m, &m->c2x, wc2, bc2, m->c2, m->c1, m->f1, m->f2);
    make_lin(m, &m->proj, wp, bp, d, m->c2 * m->f2, 16);
    {   /* classifier with the auxiliary logits as columns ncls .. ncls + naux - 1 (key-down first) */
        int no = m->ncls + m->naux;
        float *w = calloc((size_t)no * d, sizeof(float)), *b = calloc(no, sizeof(float));
        memcpy(w, wcls, sizeof(float) * m->ncls * d);
        memcpy(b, bcls, sizeof(float) * m->ncls);
        if (m->has_key) {
            memcpy(w + (size_t)m->ncls * d, wkey, sizeof(float) * d * m->naux);
            for (int j = 0; j < m->naux; j++) b[m->ncls + j] = bkey[j];
        }
        make_lin(m, &m->cls, w, b, no, d, 16);
        free(w); free(b);
    }
    /* running normalisation (features.running_normalize defaults unless the blob carries them) */
    double fps = 3200.0 / 48.0, run_s = 3.0, warm_s = 1.0;
    m->normU = 8; m->normQ = 0.9; m->normQl = 0.2; m->normMinRel = 1e-3; m->normMinAbs = 1e-5;
    if (nrm) {
        fps = nrm[0]; run_s = nrm[1]; warm_s = nrm[2]; m->normU = (int)nrm[3]; m->normQ = nrm[4]; m->normQl = nrm[5];
        m->normMinRel = nrm[6]; m->normMinAbs = nrm[7];
    }
    m->normW = (int)fmax(1.0, nearbyint(run_s * fps));
    m->normWarm = (int)fmax(1.0, nearbyint(warm_s * fps));
    m->normRhi = sqrt(-2.0 * log(1.0 - m->normQ));
    m->normRlo = sqrt(-2.0 * log(1.0 - m->normQl));
    if (m->normW * m->nf > 4096 || m->normU < 1) { dcws_free(m); return NULL; }
    int big = m->right > 2 * (m->k / 2) ? m->right : 2 * (m->k / 2);
    /* the producer may lead by right + 2 MAXP within a pass; an attention block reads up to 6 + 15 keys more */
    m->rK = mkring((uint32_t)(m->left + m->right + 2 * MAXP + 4 + 22));
    m->rK8 = mkring((m->rK.cap + 7) & ~7u);
    m->rS = mkring((uint32_t)(big + 2 * MAXP + 4));
    m->rM = mkring((uint32_t)(m->normW + m->normWarm + CHUNK + 8));
    m->rI = mkring((uint32_t)(m->normWarm + CHUNK + 2 * MAXP + 16));
    m->rC1 = mkring((uint32_t)(MAXP + 8));
    m->rX = mkring((uint32_t)(2 * (big + 2 * MAXP + 4) + 8));
    return m;
}

DCWS_API void dcws_info(const dcws_model *m, int *out) {
    int v[8] = {m->d, m->layers, m->left, m->right, m->k, m->ncls, m->naux, (int)m->rK.cap};
    memcpy(out, v, sizeof v);
}

/* bytes of state per channel */
DCWS_API long dcws_state_bytes(const dcws_model *m) {
    const long KS = 2 * (long)m->rK8.cap + 16;
    const long kv = m->attn8 ? (2 * KS * m->d + 12 * KS * m->heads + 3) / 4 : (long)m->rK.cap * 3 * m->d;
    long per_layer = kv + (long)m->rS.cap * 4 * m->d, mr = 0;   /* (in floats) */
    for (int l = 0; l < m->layers; l++) mr += m->L[l].rate == 2 ? (long)m->rX.cap * 2 * m->d : 0;
    return 4 * (per_layer * m->layers + mr + (long)m->rM.cap * m->nf + (long)m->rI.cap * m->in_ch * m->nf +
                (long)m->rC1.cap * m->c1 * m->f1);
}

DCWS_API void dcws_close(dcws_chan *c);

DCWS_API dcws_chan *dcws_open(const dcws_model *m, int mag_input) {
    dcws_chan *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->m = m;
    c->mag_input = mag_input;
    c->level = 1.f;
    c->mag = calloc((size_t)m->rM.cap * m->nf, sizeof(float));
    c->sorted = calloc((size_t)m->normW * m->nf + 8, sizeof(float));
    c->in = calloc((size_t)m->rI.cap * m->in_ch * m->nf, sizeof(float));
    c->c1 = calloc((size_t)m->rC1.cap * m->c1 * m->f1, sizeof(float));
    c->S = calloc(m->layers, sizeof(layer_s));
    for (int l = 0; c->S && l < m->layers; l++) {
        if (m->attn8) {
            const size_t KS = 2 * (size_t)m->rK8.cap + 16;
            c->S[l].k8 = calloc(KS * m->d + 64, 1);
            c->S[l].v8 = calloc(KS * m->d + 64, 1);
            c->S[l].ksc = calloc(KS * m->heads + 16, sizeof(float));
            c->S[l].vsc = calloc(KS * m->heads + 16, sizeof(float));
            c->S[l].ksum = calloc(KS * m->heads + 16, sizeof(int32_t));
        } else {
            c->S[l].kT = calloc((size_t)m->rK.cap * 2 * m->d + 32, sizeof(float));
            c->S[l].v = calloc((size_t)m->rK.cap * m->d + 32, sizeof(float));
        }
        c->S[l].x1 = calloc((size_t)m->rS.cap * m->d, sizeof(float));
        c->S[l].q = calloc((size_t)m->rS.cap * m->d, sizeof(float));
        c->S[l].x2 = calloc((size_t)m->rS.cap * m->d, sizeof(float));
        c->S[l].g = calloc((size_t)m->rS.cap * m->d, sizeof(float));
        if (m->L[l].rate == 2) {
            c->S[l].xf = calloc((size_t)m->rX.cap * m->d, sizeof(float));
            c->S[l].z = calloc((size_t)m->rX.cap * m->d, sizeof(float));
        }
    }
    int ok = c->mag && c->sorted && c->in && c->c1 && c->S;
    for (int l = 0; ok && l < m->layers; l++)
        ok = (m->attn8 ? c->S[l].k8 && c->S[l].v8 && c->S[l].ksc && c->S[l].vsc && c->S[l].ksum
                       : c->S[l].kT && c->S[l].v) && c->S[l].x1 && c->S[l].q && c->S[l].x2 && c->S[l].g &&
             (m->L[l].rate == 1 || (c->S[l].xf && c->S[l].z));
    if (!ok) { dcws_close(c); return NULL; }
    return c;
}

DCWS_API void dcws_close(dcws_chan *c) {
    if (!c) return;
    for (int l = 0; c->S && l < c->m->layers; l++) {
        free(c->S[l].kT); free(c->S[l].v); free(c->S[l].x1);
        free(c->S[l].k8); free(c->S[l].v8); free(c->S[l].ksc); free(c->S[l].vsc); free(c->S[l].ksum); free(c->S[l].q); free(c->S[l].x2); free(c->S[l].g);
        free(c->S[l].xf); free(c->S[l].z);
    }
    free(c->S); free(c->mag); free(c->sorted); free(c->in); free(c->c1);
    free(c);
}

/* output frames a push of `frames` more input frames could release at most / a flush releases */
DCWS_API long dcws_out_capacity(const dcws_chan *c, long frames) {
    const long nin = (c->mag_input ? c->nm : c->nin) + (c->ended ? 0 : frames);
    return nin > 0 ? (nin - 1) / 2 + 1 - c->emitted : 0;
}
DCWS_API long dcws_flush_capacity(const dcws_chan *c) { return dcws_out_capacity(c, 0); }

static void set_out(dcws_chan **ch, int n, float **logp, float **key, float **aux, const long *max_out) {
    for (int c = 0; c < n; c++) {
        ch[c]->olp = logp ? logp[c] : NULL;
        ch[c]->okey = key ? key[c] : NULL;
        ch[c]->oaux = aux ? aux[c] : NULL;
        ch[c]->on = 0;
        ch[c]->omax = max_out[c];
    }
}

/* in[c]: [frames[c]][nf] magnitudes (mag_input) or [frames[c]][in_ch][nf] features; outputs per channel:
 * logp[c] [max_out[c]][ncls], key[c] [max_out[c]], n_out[c] frames written. All channels share one model. */
/* a frame's few input floats (3 magnitudes, or in_ch x 3 features): fixed-size moves (a memcpy of a variable size
 * is a library call, ~5 % of a 16-channel push at d96) */
INLINE void copy_small(float *dst, const float *src, int n) {
    if (n == 3) { dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; return; }
    if (n == 6) { memcpy(dst, src, 6 * sizeof(float)); return; }
    memcpy(dst, src, (size_t)n * sizeof(float));
}

static long push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                       float **key, float **aux, const long *max_out, long *n_out) {
    if (n <= 0) return 0;
    const dcws_model *m = ch[0]->m;
    for (int c = 0; c < n; c++)
        if (max_out[c] < dcws_out_capacity(ch[c], frames[c]) || ch[c]->m != m) return -2;
    work *w = workspace(m, n);
    if (!w) return -1;
    set_out(ch, n, logp, key, aux, max_out);
    long maxf = 0;
    for (int c = 0; c < n; c++) maxf = frames[c] > maxf ? frames[c] : maxf;
    for (long a = 0; a < maxf; a += CHUNK) {
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            if (cc->ended) continue;
            long b = a + CHUNK < frames[c] ? a + CHUNK : frames[c];
            for (long i = a; i < b; i++) {
                if (cc->mag_input) {         /* a few floats a frame: a loop, not a memcpy call */
                    float *dst = RG(cc->mag, m->rM, m->nf, cc->nm);
                    const float *src = in[c] + i * m->nf;
                    copy_small(dst, src, m->nf);
                    cc->nm++;
                } else {
                    int wi = m->in_ch * m->nf;
                    float *dst = RG(cc->in, m->rI, wi, cc->nin);
                    const float *src = in[c] + i * wi;
                    copy_small(dst, src, wi);
                    cc->nin++;
                }
            }
        }
        while (pass(ch, n, w)) {}
    }
    long tot = 0;
    for (int c = 0; c < n; c++) { n_out[c] = ch[c]->on; tot += ch[c]->on; }
    return tot;
}

static long flush_multi(dcws_chan **ch, int n, float **logp, float **key, float **aux, const long *max_out,
                        long *n_out) {
    if (n <= 0) return 0;
    const dcws_model *m = ch[0]->m;
    for (int c = 0; c < n; c++)
        if (max_out[c] < dcws_flush_capacity(ch[c]) || ch[c]->m != m) return -2;
    work *w = workspace(m, n);
    if (!w) return -1;
    set_out(ch, n, logp, key, aux, max_out);
    for (int c = 0; c < n; c++) {
        dcws_chan *cc = ch[c];
        if (cc->ended) continue;
        cc->ended = 1;
        cc->nin_total = cc->mag_input ? cc->nm : cc->nin;
        cc->total = cc->nin_total > 0 ? (cc->nin_total - 1) / 2 + 1 : 0;
    }
    while (pass(ch, n, w)) {}
    long tot = 0;
    for (int c = 0; c < n; c++) { n_out[c] = ch[c]->on; tot += ch[c]->on; }
    return tot;
}

DCWS_API long dcws_push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                              float **key, const long *max_out, long *n_out) {
    return push_multi(ch, n, in, frames, logp, key, NULL, max_out, n_out);
}

/* as dcws_push_multi, plus per channel the model's further auxiliary logits (dcws_info()[6] - 1 per frame: truncated
 * start, truncated end, run together; docs/DECODER_OUTPUT_CONTRACT.md); aux NULL or aux[c] NULL: not written */
DCWS_API long dcws_push_multi_aux(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                                  float **key, float **aux, const long *max_out, long *n_out) {
    return push_multi(ch, n, in, frames, logp, key, aux, max_out, n_out);
}

DCWS_API long dcws_flush_multi(dcws_chan **ch, int n, float **logp, float **key, const long *max_out, long *n_out) {
    return flush_multi(ch, n, logp, key, NULL, max_out, n_out);
}

DCWS_API long dcws_flush_multi_aux(dcws_chan **ch, int n, float **logp, float **key, float **aux, const long *max_out,
                                   long *n_out) {
    return flush_multi(ch, n, logp, key, aux, max_out, n_out);
}

DCWS_API long dcws_push(dcws_chan *c, const float *in, long frames, float *logp, float *key, long max_out) {
    long n_out, r = dcws_push_multi(&c, 1, &in, &frames, &logp, &key, &max_out, &n_out);
    return r < 0 ? r : n_out;
}

DCWS_API long dcws_flush(dcws_chan *c, float *logp, float *key, long max_out) {
    long n_out, r = dcws_flush_multi(&c, 1, &logp, &key, &max_out, &n_out);
    return r < 0 ? r : n_out;
}
