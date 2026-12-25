/* Streaming kernel for a stream-ready narrow conformer (docs/STREAMING_KERNEL.md), optimised.
 *
 * Same results as the scalar reference dcws_ref.c (and one PyTorch pass over the whole stream), restructured for
 * throughput:
 *  - many channels per call (dcws_push_multi): every position-independent step (projections, FFNs, q/k/v, GLU,
 *    output head: ~80 % of the multiply-adds) runs as ONE GEMM over the ready frames of all channels;
 *  - GEMM micro-kernels 6 rows x 16 columns: AVX2+FMA, NEON, or portable C (chosen at compile time);
 *  - attention (per channel, over its key/value history) and the depthwise convolution vectorised over the
 *    head / channel dimension;
 *  - the running input normalisation in C (exactly features.running_normalize: q90 level and q20 floor of the
 *    trailing 3 s by selection, recomputed every 8 frames; the first second uses the first second);
 *  - bounded state: each stage takes at most MAXP frames per pass, so rings of fixed size suffice
 *    (key/value history: left + right + 2 MAXP + 4 frames; the rest: max(right, 2 k/2) + 2 MAXP + 4).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ISA_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define ISA_NEON 1
#endif

#define DCWS_API __attribute__((visibility("default")))
#define MAXP 16        /* frames per stage per pass */
#define CHUNK 32       /* input frames per channel per push step */

typedef struct { int k, n, np; float *wt, *b; } lin;   /* y = x W^T + b; wt [k][np] (transposed, zero padded) */

typedef struct {
    const float *ln1g, *ln1b, *ln2g, *ln2b;            /* FFN1 norm, FFN2 norm */
    lin f1a, f1b, f2a, f2b, qkv, wo, pi, po;
    const float *lnag, *lnab, *lncg, *lncb, *lnfg, *lnfb, *rel;
    float *wdw_t, *bdw;                                /* depthwise [k][d] (transposed), bias [d] */
} layer_w;

typedef struct {
    int d, ff, heads, layers, k, left, right, rel_max, in_ch, c1, c2, ncls, has_key, nf, f1, f2;
    int capK, capS, capI, capM, capC1;
    int normW, normWarm, normU;
    double normRhi, normRlo, normQ, normQl, normMinRel, normMinAbs;
    const float *wc1, *bc1, *wc2, *bc2, *lnig, *lnib, *lnog, *lnob;
    lin proj, cls;                                     /* cls: ncls (+ key) outputs */
    layer_w *L;
    float *raw;                                        /* the blob's floats */
    void *allocs[512];
    int nallocs;
} dcws_model;

typedef struct {
    float *kT, *v;                                     /* keys transposed [d][2 capK], values [2 capK][d]: doubled
                                                          rings, so any window of <= capK keys is contiguous */
    float *x1, *q, *x2, *g;                            /* [capS][d] */
    long nA, nB, nC;
} layer_s;

typedef struct {
    const dcws_model *m;
    int mag_input;
    float *mag; long nm, nn; float level, gain;        /* normalisation: raw magnitudes ring [capM][nf] */
    float *in; long nin;                               /* normalised features ring [capI][in_ch * nf] */
    float *c1; long nc1, nfe;                          /* conv1 ring [capC1][c1 * f1] */
    layer_s *S;
    int ended;
    long nin_total, total;
    float *olp, *okey; long on, omax;                  /* output cursor of the current call */
} dcws_chan;

static inline float *RG(float *ring, int cap, int w, long t) { return ring + (size_t)(t % cap) * w; }

/* ---------------- GEMM ---------------- */

static void gemm(const lin *L, const float *X, int ldx, int rows, float *Y, int ldy) {
    const int k = L->k, np = L->np;
    const float *W = L->wt, *B = L->b;
    int r = 0;
#if ISA_AVX2
    for (; r + 6 <= rows; r += 6) {
        const float *x0 = X + (size_t)r * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx, *x4 = x3 + ldx,
                    *x5 = x4 + ldx;
        float *y0 = Y + (size_t)r * ldy;
        for (int j = 0; j < np; j += 16) {
            __m256 b0 = _mm256_loadu_ps(B + j), b1 = _mm256_loadu_ps(B + j + 8);
            __m256 a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1, a30 = b0, a31 = b1, a40 = b0,
                   a41 = b1, a50 = b0, a51 = b1;
            const float *w = W + j;
            for (int kk = 0; kk < k; kk++, w += np) {
                __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8), x;
                x = _mm256_broadcast_ss(x0 + kk); a00 = _mm256_fmadd_ps(x, w0, a00); a01 = _mm256_fmadd_ps(x, w1, a01);
                x = _mm256_broadcast_ss(x1 + kk); a10 = _mm256_fmadd_ps(x, w0, a10); a11 = _mm256_fmadd_ps(x, w1, a11);
                x = _mm256_broadcast_ss(x2 + kk); a20 = _mm256_fmadd_ps(x, w0, a20); a21 = _mm256_fmadd_ps(x, w1, a21);
                x = _mm256_broadcast_ss(x3 + kk); a30 = _mm256_fmadd_ps(x, w0, a30); a31 = _mm256_fmadd_ps(x, w1, a31);
                x = _mm256_broadcast_ss(x4 + kk); a40 = _mm256_fmadd_ps(x, w0, a40); a41 = _mm256_fmadd_ps(x, w1, a41);
                x = _mm256_broadcast_ss(x5 + kk); a50 = _mm256_fmadd_ps(x, w0, a50); a51 = _mm256_fmadd_ps(x, w1, a51);
            }
            float *y = y0 + j;
            _mm256_storeu_ps(y, a00); _mm256_storeu_ps(y + 8, a01); y += ldy;
            _mm256_storeu_ps(y, a10); _mm256_storeu_ps(y + 8, a11); y += ldy;
            _mm256_storeu_ps(y, a20); _mm256_storeu_ps(y + 8, a21); y += ldy;
            _mm256_storeu_ps(y, a30); _mm256_storeu_ps(y + 8, a31); y += ldy;
            _mm256_storeu_ps(y, a40); _mm256_storeu_ps(y + 8, a41); y += ldy;
            _mm256_storeu_ps(y, a50); _mm256_storeu_ps(y + 8, a51);
        }
    }
    for (; r < rows; r++) {
        const float *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        for (int j = 0; j < np; j += 16) {
            __m256 a0 = _mm256_loadu_ps(B + j), a1 = _mm256_loadu_ps(B + j + 8);
            const float *w = W + j;
            for (int kk = 0; kk < k; kk++, w += np) {
                __m256 xv = _mm256_broadcast_ss(x + kk);
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + 8), a1);
            }
            _mm256_storeu_ps(y + j, a0);
            _mm256_storeu_ps(y + j + 8, a1);
        }
    }
#elif ISA_NEON
    for (; r + 6 <= rows; r += 6) {
        const float *xs[6];
        for (int i = 0; i < 6; i++) xs[i] = X + (size_t)(r + i) * ldx;
        for (int j = 0; j < np; j += 16) {
            float32x4_t a[6][4];
            for (int i = 0; i < 6; i++)
                for (int v = 0; v < 4; v++) a[i][v] = vld1q_f32(B + j + 4 * v);
            const float *w = W + j;
            for (int kk = 0; kk < k; kk++, w += np) {
                float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8), w3 = vld1q_f32(w + 12);
                for (int i = 0; i < 6; i++) {
                    float xv = xs[i][kk];
                    a[i][0] = vfmaq_n_f32(a[i][0], w0, xv); a[i][1] = vfmaq_n_f32(a[i][1], w1, xv);
                    a[i][2] = vfmaq_n_f32(a[i][2], w2, xv); a[i][3] = vfmaq_n_f32(a[i][3], w3, xv);
                }
            }
            for (int i = 0; i < 6; i++)
                for (int v = 0; v < 4; v++) vst1q_f32(Y + (size_t)(r + i) * ldy + j + 4 * v, a[i][v]);
        }
    }
#endif
    for (; r < rows; r++) {                            /* portable C (and the NEON remainder) */
        const float *x = X + (size_t)r * ldx;
        float *y = Y + (size_t)r * ldy;
        for (int j = 0; j < np; j++) y[j] = B[j];
        for (int kk = 0; kk < k; kk++) {
            const float xv = x[kk], *w = W + (size_t)kk * np;
            for (int j = 0; j < np; j++) y[j] += xv * w[j];
        }
    }
}

/* ---------------- small vector helpers ---------------- */

/* one head of one query: scores over n contiguous keys (kT rows of stride ks), softmax, values (rows of
 * stride ldv). sc: n floats, preset to the relative bias; q already scaled. */
static void attn_head(const float *q, const float *kT, int ks, const float *V, int ldv, int dh, int n, float *sc,
                      float *out) {
    int j = 0;
#if ISA_AVX2
    for (; j + 32 <= n; j += 32) {
        __m256 a0 = _mm256_loadu_ps(sc + j), a1 = _mm256_loadu_ps(sc + j + 8), a2 = _mm256_loadu_ps(sc + j + 16),
               a3 = _mm256_loadu_ps(sc + j + 24);
        for (int i = 0; i < dh; i++) {
            const float *kr = kT + (size_t)i * ks + j;
            __m256 qv = _mm256_broadcast_ss(q + i);
            a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr), a0);
            a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr + 8), a1);
            a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr + 16), a2);
            a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(kr + 24), a3);
        }
        _mm256_storeu_ps(sc + j, a0); _mm256_storeu_ps(sc + j + 8, a1);
        _mm256_storeu_ps(sc + j + 16, a2); _mm256_storeu_ps(sc + j + 24, a3);
    }
    for (; j + 8 <= n; j += 8) {
        __m256 a = _mm256_loadu_ps(sc + j);
        for (int i = 0; i < dh; i++) a = _mm256_fmadd_ps(_mm256_broadcast_ss(q + i), _mm256_loadu_ps(kT + (size_t)i * ks + j), a);
        _mm256_storeu_ps(sc + j, a);
    }
#endif
    for (int i = 0; i < dh; i++) {                     /* the rest (all of it without AVX2: auto-vectorised) */
        const float qi = q[i], *kr = kT + (size_t)i * ks;
        for (int jj = j; jj < n; jj++) sc[jj] += qi * kr[jj];
    }
    float mx = sc[0];
    for (int jj = 1; jj < n; jj++) mx = sc[jj] > mx ? sc[jj] : mx;
    float z = 0.f;
    for (int jj = 0; jj < n; jj++) { sc[jj] = expf(sc[jj] - mx); z += sc[jj]; }
    const float iz = 1.f / z;
#if ISA_AVX2
    if (dh == 16 || dh == 24 || dh == 32) {
        __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
        const float *v = V;
        if (dh == 16)
            for (int jj = 0; jj < n; jj++, v += ldv) {
                __m256 p = _mm256_broadcast_ss(sc + jj);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), o0); o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8), o1);
            }
        else if (dh == 24)
            for (int jj = 0; jj < n; jj++, v += ldv) {
                __m256 p = _mm256_broadcast_ss(sc + jj);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), o0); o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8), o1);
                o2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 16), o2);
            }
        else
            for (int jj = 0; jj < n; jj++, v += ldv) {
                __m256 p = _mm256_broadcast_ss(sc + jj);
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), o0); o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8), o1);
                o2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 16), o2); o3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 24), o3);
            }
        __m256 s8 = _mm256_set1_ps(iz);
        _mm256_storeu_ps(out, _mm256_mul_ps(o0, s8));
        _mm256_storeu_ps(out + 8, _mm256_mul_ps(o1, s8));
        if (dh >= 24) _mm256_storeu_ps(out + 16, _mm256_mul_ps(o2, s8));
        if (dh == 32) _mm256_storeu_ps(out + 24, _mm256_mul_ps(o3, s8));
        return;
    }
#endif
    float acc[256];
    for (int i = 0; i < dh; i++) acc[i] = 0.f;
    for (int jj = 0; jj < n; jj++) {
        const float p = sc[jj], *v = V + (size_t)jj * ldv;
        for (int i = 0; i < dh; i++) acc[i] += p * v[i];
    }
    for (int i = 0; i < dh; i++) out[i] = acc[i] * iz;
}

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

static inline float silu(float x) { return x / (1.f + expf(-x)); }
static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* ---------------- workspace ---------------- */

typedef struct {
    int rows_max;
    float *P, *P2, *X, *N, *H, *O, *A;               /* [rows][wide] */
    int wide;
    float *sc;
    int *seg;                                          /* per channel: rows in this stage */
    long *tt;                                          /* per row: frame index */
    int *cc;                                           /* per row: channel */
} work;

static int work_init(work *w, const dcws_model *m, int nch) {
    w->rows_max = nch * MAXP + 8;
    int wide = 3 * m->d;
    if (m->ff > wide) wide = m->ff;
    if (m->cls.np > wide) wide = m->cls.np;
    if (m->c2 * m->f2 > wide) wide = m->c2 * m->f2;
    w->wide = wide;
    size_t sz = (size_t)w->rows_max * wide;
    w->P = malloc(sz * sizeof(float)); w->P2 = malloc(sz * sizeof(float)); w->X = malloc(sz * sizeof(float));
    w->N = malloc(sz * sizeof(float)); w->H = malloc(sz * sizeof(float)); w->O = malloc(sz * sizeof(float));
    w->A = malloc(sz * sizeof(float));
    w->sc = malloc((size_t)(m->left + m->right + 2) * sizeof(float));
    w->seg = malloc((size_t)nch * sizeof(int));
    w->tt = malloc((size_t)w->rows_max * sizeof(long));
    w->cc = malloc((size_t)w->rows_max * sizeof(int));
    return w->P && w->P2 && w->X && w->N && w->H && w->O && w->A && w->sc && w->seg && w->tt && w->cc;
}

static void work_free(work *w) {
    free(w->P); free(w->P2); free(w->X); free(w->N); free(w->H); free(w->O); free(w->A); free(w->sc);
    free(w->seg); free(w->tt); free(w->cc);
}

/* ---------------- running normalisation ---------------- */

static float kth(float *v, int n, int k) {           /* k-th smallest (0-based), partially reorders v */
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float p = v[(lo + hi) >> 1];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] < p) i++;
            while (v[j] > p) j--;
            if (i <= j) { float t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else return v[k];
    }
    return v[k];
}

static void norm_step(dcws_chan *c) {
    const dcws_model *m = c->m;
    int nf = m->nf, wi = m->in_ch * nf;
    float buf[4096];
    while (c->nn < c->nm) {
        long t = c->nn;
        if (!(c->nm >= (t + 1 > m->normWarm ? t + 1 : m->normWarm) || c->ended)) break;
        if (t % m->normU == 0) {
            long hi = t + 1 > m->normWarm ? t + 1 : m->normWarm;
            if (hi > c->nm) hi = c->nm;                /* only when ended: hi = min(T, ...) */
            long lo = hi - m->normW > 0 ? hi - m->normW : 0;
            int n = 0;
            for (long u = lo; u < hi; u++) {
                const float *x = RG(c->mag, m->capM, nf, u);
                for (int f = 0; f < nf; f++) buf[n++] = x[f];
            }
            float vmax = buf[0];
            for (int i = 1; i < n; i++) vmax = buf[i] > vmax ? buf[i] : vmax;
            double vhi = kth(buf, n, (int)floor(m->normQ * (n - 1)));
            double vlo = kth(buf, n, (int)floor(m->normQl * (n - 1)));
            double lev = vhi / m->normRhi;
            if (vmax * m->normMinRel > lev) lev = vmax * m->normMinRel;
            if (m->normMinAbs > lev) lev = m->normMinAbs;
            double fl = vlo / m->normRlo;
            if (m->normMinAbs > fl) fl = m->normMinAbs;
            c->level = (float)lev;
            c->gain = logf(c->level / (float)fl);
        }
        const float *x = RG(c->mag, m->capM, nf, t);
        float *o = RG(c->in, m->capI, wi, c->nin);
        for (int f = 0; f < nf; f++) {
            o[f] = log1pf(x[f] / c->level);
            for (int ch = 1; ch < m->in_ch; ch++) o[ch * nf + f] = c->gain;
        }
        c->nin++;
        c->nn++;
    }
}

/* ---------------- front end (scalar: ~1 % of the work) ---------------- */

static int front_step(dcws_chan *c, float *Z, int ldz) {
    const dcws_model *m = c->m;
    int wi = m->in_ch * m->nf, w1 = m->c1 * m->f1, produced = 0;
    for (;;) {
        int prog = 0, all_in = c->ended && c->nin == c->nin_total;
        long o = c->nc1;
        if (o < c->nfe + MAXP + 2 && ((c->nin >= 2 * o + 2) || (all_in && o < c->total))) {
            float *y = RG(c->c1, m->capC1, w1, o);
            for (int oc = 0; oc < m->c1; oc++)
                for (int fo = 0; fo < m->f1; fo++) {
                    float a = m->bc1[oc];
                    for (int ic = 0; ic < m->in_ch; ic++)
                        for (int kt = 0; kt < 3; kt++) {
                            long ti = 2 * o - 1 + kt;
                            if (ti < 0 || ti >= c->nin) continue;
                            const float *xi = RG(c->in, m->capI, wi, ti) + ic * m->nf;
                            for (int kf = 0; kf < 3; kf++) {
                                int fi = 2 * fo - 1 + kf;
                                if (fi < 0 || fi >= m->nf) continue;
                                a += m->wc1[((oc * m->in_ch + ic) * 3 + kt) * 3 + kf] * xi[fi];
                            }
                        }
                    y[oc * m->f1 + fo] = a > 0.f ? a : 0.f;
                }
            c->nc1++;
            prog = 1;
        }
        o = c->nfe;
        if (produced < MAXP && o < c->nc1 && (c->nc1 >= o + 2 || (all_in && c->nc1 >= c->total))) {
            float *z = Z + (size_t)produced * ldz;
            for (int oc = 0; oc < m->c2; oc++)
                for (int fo = 0; fo < m->f2; fo++) {
                    float a = m->bc2[oc];
                    for (int ic = 0; ic < m->c1; ic++)
                        for (int kt = 0; kt < 3; kt++) {
                            long tc = o - 1 + kt;
                            if (tc < 0 || tc >= c->nc1) continue;
                            const float *xi = RG(c->c1, m->capC1, w1, tc) + ic * m->f1;
                            for (int kf = 0; kf < 3; kf++) {
                                int fi = 2 * fo - 1 + kf;
                                if (fi < 0 || fi >= m->f1) continue;
                                a += m->wc2[((oc * m->c1 + ic) * 3 + kt) * 3 + kf] * xi[fi];
                            }
                        }
                    z[oc * m->f2 + fo] = a > 0.f ? a : 0.f;
                }
            c->nfe++;
            produced++;
            prog = 1;
        }
        if (!prog) break;
    }
    return produced;
}

/* x += 0.5 FFN(x) over rows (in place in X) */
static void ffn_half_rows(const dcws_model *m, work *w, float *X, int rows, const float *g, const float *b,
                          const lin *fa, const lin *fb) {
    int ld = w->wide;
    ln_rows(X, ld, w->N, ld, rows, m->d, g, b);
    gemm(fa, w->N, ld, rows, w->H, ld);
    for (int r = 0; r < rows; r++) {
        float *h = w->H + (size_t)r * ld;
        for (int i = 0; i < m->ff; i++) h[i] = silu(h[i]);
    }
    gemm(fb, w->H, ld, rows, w->O, ld);
    for (int r = 0; r < rows; r++) {
        float *x = X + (size_t)r * ld;
        const float *o = w->O + (size_t)r * ld;
        for (int i = 0; i < m->d; i++) x[i] += 0.5f * o[i];
    }
}

/* one pass over all channels: returns 1 if anything was computed */
static int pass(dcws_chan **ch, int n, work *w) {
    const dcws_model *m = ch[0]->m;
    const int d = m->d, ld = w->wide, dh = d / m->heads, K2 = m->k / 2;
    int prog = 0, rows = 0;
    /* normalisation + front end -> P rows (layer 0 input) */
    for (int c = 0; c < n; c++) {
        if (ch[c]->mag_input) norm_step(ch[c]);
        int k = front_step(ch[c], w->X + (size_t)rows * ld, ld);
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
        /* A: x1 = x + FFN1 / 2; q, k, v of LN(x1) */
        if (rows) {
            memcpy(w->A, w->P, (size_t)rows * ld * sizeof(float));
            ffn_half_rows(m, w, w->A, rows, L->ln1g, L->ln1b, &L->f1a, &L->f1b);
            ln_rows(w->A, ld, w->N, ld, rows, d, L->lnag, L->lnab);
            gemm(&L->qkv, w->N, ld, rows, w->H, ld);
            int r = 0;
            for (int c = 0; c < n; c++) {
                layer_s *s = &ch[c]->S[l];
                for (int i = 0; i < w->seg[c]; i++, r++) {
                    long t = s->nA++;
                    const float *qkv = w->H + (size_t)r * ld;
                    memcpy(RG(s->x1, m->capS, d, t), w->A + (size_t)r * ld, d * sizeof(float));
                    memcpy(RG(s->q, m->capS, d, t), qkv, d * sizeof(float));
                    const int K = m->capK, idx = (int)(t % K);
                    for (int i = 0; i < d; i++)
                        s->kT[(size_t)i * 2 * K + idx] = s->kT[(size_t)i * 2 * K + idx + K] = qkv[d + i];
                    memcpy(s->v + (size_t)idx * d, qkv + 2 * d, d * sizeof(float));
                    memcpy(s->v + (size_t)(idx + K) * d, qkv + 2 * d, d * sizeof(float));
                }
            }
        }
        /* B: banded attention with relative bias; x2 = x1 + attention; GLU of LN(x2) */
        int rb = 0;
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            layer_s *s = &cc->S[l];
            long lim = (cc->ended && s->nA >= cc->total) ? cc->total : s->nA - m->right;
            long cnt = lim - s->nB;
            if (cnt > MAXP) cnt = MAXP;
            for (long i = 0; i < cnt; i++, rb++) {
                long t = s->nB + i;
                long lo = t - m->left > 0 ? t - m->left : 0;
                long hi = t + m->right < s->nA - 1 ? t + m->right : s->nA - 1;
                const float *q = RG(s->q, m->capS, d, t);
                float *att = w->A + (size_t)rb * ld;
                const float scale = 1.f / sqrtf((float)dh);
                const int K = m->capK, base = (int)(lo % K), nk = (int)(hi - lo + 1);
                float qs[256];
                for (int h = 0; h < m->heads; h++) {
                    const float *rel = L->rel + h * (2 * m->rel_max + 1) + m->rel_max;
                    for (int j = 0; j < nk; j++) {
                        long off = lo + j - t;
                        if (off > m->rel_max) off = m->rel_max;
                        if (off < -m->rel_max) off = -m->rel_max;
                        w->sc[j] = rel[off];
                    }
                    for (int i = 0; i < dh; i++) qs[i] = q[h * dh + i] * scale;
                    attn_head(qs, s->kT + (size_t)h * dh * 2 * K + base, 2 * K, s->v + (size_t)base * d + h * dh, d,
                              dh, nk, w->sc, att + h * dh);
                }
                w->cc[rb] = c;
                w->tt[rb] = t;
            }
            s->nB += cnt > 0 ? cnt : 0;
        }
        if (rb) {
            prog = 1;
            gemm(&L->wo, w->A, ld, rb, w->O, ld);
            for (int r = 0; r < rb; r++) {
                layer_s *s = &ch[w->cc[r]]->S[l];
                const float *x1 = RG(s->x1, m->capS, d, w->tt[r]);
                float *x2 = w->X + (size_t)r * ld;
                const float *o = w->O + (size_t)r * ld;
                for (int i = 0; i < d; i++) x2[i] = x1[i] + o[i];
            }
            ln_rows(w->X, ld, w->N, ld, rb, d, L->lncg, L->lncb);
            gemm(&L->pi, w->N, ld, rb, w->H, ld);
            for (int r = 0; r < rb; r++) {
                layer_s *s = &ch[w->cc[r]]->S[l];
                long t = w->tt[r];
                memcpy(RG(s->x2, m->capS, d, t), w->X + (size_t)r * ld, d * sizeof(float));
                float *g = RG(s->g, m->capS, d, t);
                const float *p = w->H + (size_t)r * ld;
                for (int i = 0; i < d; i++) g[i] = p[i] * sigm(p[d + i]);
            }
        }
        /* C: depthwise conv + SiLU, pointwise, + x2; FFN2 / 2; final LN -> next P */
        int rc = 0;
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            layer_s *s = &cc->S[l];
            long lim = (cc->ended && s->nB >= cc->total) ? cc->total : s->nB - K2;
            long cnt = lim - s->nC;
            if (cnt > MAXP) cnt = MAXP;
            if (cnt < 0) cnt = 0;
            for (long i = 0; i < cnt; i++, rc++) {
                long t = s->nC + i;
                float *y = w->A + (size_t)rc * ld;
                memcpy(y, L->bdw, d * sizeof(float));
                for (int j = 0; j < m->k; j++) {
                    long u = t - K2 + j;
                    if (u < 0 || u >= s->nB) continue;
                    const float *g = RG(s->g, m->capS, d, u), *wj = L->wdw_t + (size_t)j * d;
                    for (int i2 = 0; i2 < d; i2++) y[i2] += wj[i2] * g[i2];
                }
                for (int i2 = 0; i2 < d; i2++) y[i2] = silu(y[i2]);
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
                const float *x2 = RG(ch[w->cc[r]]->S[l].x2, m->capS, d, w->tt[r]);
                float *x = w->X + (size_t)r * ld;
                const float *o = w->O + (size_t)r * ld;
                for (int i = 0; i < d; i++) x[i] = x2[i] + o[i];
            }
            ffn_half_rows(m, w, w->X, rc, L->ln2g, L->ln2b, &L->f2a, &L->f2b);
            ln_rows(w->X, ld, w->P, ld, rc, d, L->lnfg, L->lnfb);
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
                if (cc->on < cc->omax) {
                    if (cc->olp)
                        for (int j = 0; j < m->ncls; j++) cc->olp[cc->on * m->ncls + j] = lg[j] - lse;
                    if (cc->okey) cc->okey[cc->on] = m->has_key ? lg[m->ncls] : 0.f;
                    cc->on++;
                }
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

DCWS_API void dcws_free(dcws_model *m) {
    if (!m) return;
    for (int i = 0; i < m->nallocs; i++) free(m->allocs[i]);
    free(m->raw);
    free(m->L);
    free(m);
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
    m->rel_max = h[7]; m->in_ch = h[8]; m->c1 = h[9]; m->c2 = h[10]; m->ncls = h[11]; m->has_key = h[12];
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
    const float *wp, *bp, *wcls, *bcls, *wkey = NULL, *bkey = NULL, *nrm = NULL;
    m->L = calloc(m->layers, sizeof(layer_w));
    TAKE(m->wc1, m->c1 * m->in_ch * 9); TAKE(m->bc1, m->c1);
    TAKE(m->wc2, m->c2 * m->c1 * 9); TAKE(m->bc2, m->c2);
    TAKE(wp, d * m->c2 * m->f2); TAKE(bp, d); TAKE(m->lnig, d); TAKE(m->lnib, d);
    struct { const float *f1g, *f1b, *f1w1, *f1b1, *f1w2, *f1b2, *ag, *ab, *wqkv, *bqkv, *wo, *bo, *rel,
             *cg, *cb, *wpi, *bpi, *wdw, *bdw, *wpo, *bpo, *f2g, *f2b, *f2w1, *f2b1, *f2w2, *f2b2, *fg, *fb; } t;
    for (int l = 0; l < m->layers; l++) {
        TAKE(t.f1g, d); TAKE(t.f1b, d); TAKE(t.f1w1, ff * d); TAKE(t.f1b1, ff); TAKE(t.f1w2, d * ff); TAKE(t.f1b2, d);
        TAKE(t.ag, d); TAKE(t.ab, d); TAKE(t.wqkv, 3 * d * d); TAKE(t.bqkv, 3 * d); TAKE(t.wo, d * d); TAKE(t.bo, d);
        TAKE(t.rel, m->heads * R2);
        TAKE(t.cg, d); TAKE(t.cb, d); TAKE(t.wpi, 2 * d * d); TAKE(t.bpi, 2 * d); TAKE(t.wdw, d * m->k); TAKE(t.bdw, d);
        TAKE(t.wpo, d * d); TAKE(t.bpo, d);
        TAKE(t.f2g, d); TAKE(t.f2b, d); TAKE(t.f2w1, ff * d); TAKE(t.f2b1, ff); TAKE(t.f2w2, d * ff); TAKE(t.f2b2, d);
        TAKE(t.fg, d); TAKE(t.fb, d);
        if (bad) break;
        layer_w *L = &m->L[l];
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
    if (m->has_key) { TAKE(wkey, d); TAKE(bkey, 1); }
    if (h[14]) TAKE(nrm, 8);
#undef TAKE
    free(raw);
    if (bad || p != end) { dcws_free(m); return NULL; }
    make_lin(m, &m->proj, wp, bp, d, m->c2 * m->f2, 16);
    {   /* classifier with the key-down logit as column ncls */
        int no = m->ncls + (m->has_key ? 1 : 0);
        float *w = calloc((size_t)no * d, sizeof(float)), *b = calloc(no, sizeof(float));
        memcpy(w, wcls, sizeof(float) * m->ncls * d);
        memcpy(b, bcls, sizeof(float) * m->ncls);
        if (m->has_key) { memcpy(w + (size_t)m->ncls * d, wkey, sizeof(float) * d); b[m->ncls] = bkey[0]; }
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
    m->capK = m->left + m->right + 2 * MAXP + 4;   /* producer may lead by right + 2 MAXP within a pass */
    m->capS = big + 2 * MAXP + 4;
    m->capM = m->normW + m->normWarm + CHUNK + 8;
    m->capI = m->normWarm + CHUNK + 2 * MAXP + 16;
    m->capC1 = MAXP + 8;
    return m;
}

DCWS_API void dcws_info(const dcws_model *m, int *out) {
    int v[8] = {m->d, m->layers, m->left, m->right, m->k, m->ncls, m->has_key, m->capK};
    memcpy(out, v, sizeof v);
}

/* bytes of state per channel */
DCWS_API long dcws_state_bytes(const dcws_model *m) {
    long per_layer = (long)m->capK * 4 * m->d + (long)m->capS * 4 * m->d;
    return 4 * (per_layer * m->layers + (long)m->capM * m->nf + (long)m->capI * m->in_ch * m->nf +
                (long)m->capC1 * m->c1 * m->f1);
}

DCWS_API dcws_chan *dcws_open(const dcws_model *m, int mag_input) {
    dcws_chan *c = calloc(1, sizeof *c);
    c->m = m;
    c->mag_input = mag_input;
    c->level = 1.f;
    c->mag = calloc((size_t)m->capM * m->nf, sizeof(float));
    c->in = calloc((size_t)m->capI * m->in_ch * m->nf, sizeof(float));
    c->c1 = calloc((size_t)m->capC1 * m->c1 * m->f1, sizeof(float));
    c->S = calloc(m->layers, sizeof(layer_s));
    for (int l = 0; l < m->layers; l++) {
        c->S[l].kT = calloc((size_t)m->capK * 2 * m->d, sizeof(float));
        c->S[l].v = calloc((size_t)m->capK * 2 * m->d, sizeof(float));
        c->S[l].x1 = calloc((size_t)m->capS * m->d, sizeof(float));
        c->S[l].q = calloc((size_t)m->capS * m->d, sizeof(float));
        c->S[l].x2 = calloc((size_t)m->capS * m->d, sizeof(float));
        c->S[l].g = calloc((size_t)m->capS * m->d, sizeof(float));
    }
    return c;
}

DCWS_API void dcws_close(dcws_chan *c) {
    if (!c) return;
    for (int l = 0; l < c->m->layers; l++) {
        free(c->S[l].kT); free(c->S[l].v); free(c->S[l].x1); free(c->S[l].q); free(c->S[l].x2); free(c->S[l].g);
    }
    free(c->S); free(c->mag); free(c->in); free(c->c1);
    free(c);
}

static void set_out(dcws_chan **ch, int n, float **logp, float **key, const long *max_out) {
    for (int c = 0; c < n; c++) {
        ch[c]->olp = logp ? logp[c] : NULL;
        ch[c]->okey = key ? key[c] : NULL;
        ch[c]->on = 0;
        ch[c]->omax = max_out[c];
    }
}

/* in[c]: [frames[c]][nf] magnitudes (mag_input) or [frames[c]][in_ch][nf] features; outputs per channel:
 * logp[c] [max_out[c]][ncls], key[c] [max_out[c]], n_out[c] frames written. All channels share one model. */
DCWS_API long dcws_push_multi(dcws_chan **ch, int n, const float *const *in, const long *frames, float **logp,
                              float **key, const long *max_out, long *n_out) {
    if (n <= 0) return 0;
    const dcws_model *m = ch[0]->m;
    work w;
    if (!work_init(&w, m, n)) { work_free(&w); return -1; }
    set_out(ch, n, logp, key, max_out);
    long maxf = 0;
    for (int c = 0; c < n; c++) maxf = frames[c] > maxf ? frames[c] : maxf;
    for (long a = 0; a < maxf; a += CHUNK) {
        for (int c = 0; c < n; c++) {
            dcws_chan *cc = ch[c];
            if (cc->ended) continue;
            long b = a + CHUNK < frames[c] ? a + CHUNK : frames[c];
            for (long i = a; i < b; i++) {
                if (cc->mag_input) {
                    memcpy(RG(cc->mag, m->capM, m->nf, cc->nm), in[c] + i * m->nf, sizeof(float) * m->nf);
                    cc->nm++;
                } else {
                    int wi = m->in_ch * m->nf;
                    memcpy(RG(cc->in, m->capI, wi, cc->nin), in[c] + i * wi, sizeof(float) * wi);
                    cc->nin++;
                }
            }
        }
        while (pass(ch, n, &w)) {}
    }
    long tot = 0;
    for (int c = 0; c < n; c++) { n_out[c] = ch[c]->on; tot += ch[c]->on; }
    work_free(&w);
    return tot;
}

DCWS_API long dcws_flush_multi(dcws_chan **ch, int n, float **logp, float **key, const long *max_out, long *n_out) {
    if (n <= 0) return 0;
    const dcws_model *m = ch[0]->m;
    work w;
    if (!work_init(&w, m, n)) { work_free(&w); return -1; }
    set_out(ch, n, logp, key, max_out);
    for (int c = 0; c < n; c++) {
        dcws_chan *cc = ch[c];
        if (cc->ended) continue;
        cc->ended = 1;
        cc->nin_total = cc->mag_input ? cc->nm : cc->nin;
        cc->total = cc->nin_total > 0 ? (cc->nin_total - 1) / 2 + 1 : 0;
    }
    while (pass(ch, n, &w)) {}
    long tot = 0;
    for (int c = 0; c < n; c++) { n_out[c] = ch[c]->on; tot += ch[c]->on; }
    work_free(&w);
    return tot;
}

DCWS_API long dcws_push(dcws_chan *c, const float *in, long frames, float *logp, float *key, long max_out) {
    long n_out;
    return dcws_push_multi(&c, 1, &in, &frames, &logp, &key, &max_out, &n_out) < 0 ? -1 : n_out;
}

DCWS_API long dcws_flush(dcws_chan *c, float *logp, float *key, long max_out) {
    long n_out;
    return dcws_flush_multi(&c, 1, &logp, &key, &max_out, &n_out) < 0 ? -1 : n_out;
}
