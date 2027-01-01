/* SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE) */
/* Streaming kernel for a stream-ready narrow conformer (docs/STREAMING_KERNEL.md): the SCALAR REFERENCE
 * (libdcws_ref.so; the optimised kernel is dcws.c), kept for parity tests.
 *
 * Every output frame is computed once. Input: normalised feature frames [in_ch][n_freq] (running normalisation,
 * done by the caller for now). The stream is processed one input frame at a time; after each frame every stage
 * computes what has become computable, so each stage leads the next by a bounded number of frames and fixed ring
 * buffers suffice:
 *   front end: conv1 (stride 2 in time) -> conv2 -> projection -> LayerNorm      (1 output frame of lookahead)
 *   per layer  A: x1 = x + FFN1/2, q k v of LN(x1)                                 (per frame)
 *              B: attention over [t - left, t + right] + relative bias, x2, GLU   (needs k, v to t + right)
 *              C: depthwise conv over [t - k/2, t + k/2], SiLU, pointwise, FFN2/2, final LN (needs GLU to t + k/2)
 *   output: LayerNorm, classifier, log-softmax, key-down logit.
 * Frames outside the stream are zero padding (convolutions) or absent (attention keys), exactly as one forward
 * pass of NarrowConformer over the whole stream (equal to subnoise.streaming.stream_forward).
 * Multirate models (header slot 15; ModelConfig.layer_rates): a rate-2 layer merges input frame pairs (2i, 2i+1)
 * by its pair projection (a last odd frame pairs with zeros), runs A-C on the merged frames with its band halved
 * (ceil), and adds its change y_i - z_i to both full-rate frames of the pair.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DCWS_API __attribute__((visibility("default")))

typedef struct {
    const float *ln1g, *ln1b, *w1, *b1, *w2, *b2;
} ffn_w;

typedef struct {
    ffn_w f1, f2;
    const float *lnag, *lnab, *wqkv, *bqkv, *wo, *bo, *rel;
    const float *lncg, *lncb, *wpi, *bpi, *wdw, *bdw, *wpo, *bpo;
    const float *lnfg, *lnfb;
    int rate, left, right;             /* multirate: frame period (1, 2) and band in the layer's own frames */
    const float *wdn, *bdn;            /* rate 2: pair projection [d][2d], [d] */
} layer_w;

typedef struct {
    int d, ff, heads, layers, k, left, right, rel_max, in_ch, c1, c2, ncls, has_key, nf;
    int f1, f2, cap;                   /* front-end freq sizes, ring capacity (power of 2) */
    float *data;
    const float *wc1, *bc1, *wc2, *bc2, *wp, *bp, *lnig, *lnib, *lnog, *lnob, *wcls, *bcls, *wkey, *bkey;
    layer_w *L;
} dcws_model;

typedef struct {
    float *x1, *qkv, *x2, *g;          /* rings [cap][d], [cap][3d], [cap][d], [cap][d] */
    long nin, nA, nB, nC;              /* frames received (input = previous stage's output), done by A, B, C */
    float *xf, *z;                     /* rate 2: full-rate input ring [cap][d], merged frames [cap][d] */
    long nfull, npair;                 /* rate 2: full-rate frames received, pairs merged */
} layer_s;

typedef struct {
    const dcws_model *m;
    float *in, *c1;                    /* rings [cap][in_ch*nf], [cap][c1*f1] */
    long nin, nc1, nfe;                /* input frames, conv1 frames, front-end output frames */
    layer_s *S;
    long nout;
    int ended;
    long total;                        /* output frames of the whole stream (known once ended) */
    float *tmp;                        /* scratch */
    float *out_lp, *out_key;           /* caller's output cursor */
    long out_n, out_max;
} dcws_chan;

static float *R(float *ring, int cap, int w, long t) { return ring + (size_t)(t & (cap - 1)) * w; }

static void layer_norm(const float *x, float *y, const float *g, const float *b, int n) {
    double m = 0, v = 0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    v /= n;
    float r = (float)(1.0 / sqrt(v + 1e-5));
    for (int i = 0; i < n; i++) y[i] = (float)((x[i] - m) * r) * g[i] + b[i];
}

static void linear(const float *x, float *y, const float *w, const float *b, int nin, int nout) {
    for (int o = 0; o < nout; o++) {
        float s = b ? b[o] : 0.f;
        const float *wr = w + (size_t)o * nin;
        for (int i = 0; i < nin; i++) s += wr[i] * x[i];
        y[o] = s;
    }
}

static float silu(float x) { return x / (1.f + expf(-x)); }
static float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* x += 0.5 * FFN(x) */
static void ffn_half(const dcws_model *m, const ffn_w *f, float *x, float *tmp) {
    float *n = tmp, *h = tmp + m->d, *o = h + m->ff;
    layer_norm(x, n, f->ln1g, f->ln1b, m->d);
    linear(n, h, f->w1, f->b1, m->d, m->ff);
    for (int i = 0; i < m->ff; i++) h[i] = silu(h[i]);
    linear(h, o, f->w2, f->b2, m->ff, m->d);
    for (int i = 0; i < m->d; i++) x[i] += 0.5f * o[i];
}

static void emit(dcws_chan *c, const float *x) {
    const dcws_model *m = c->m;
    float *h = c->tmp, *lg = c->tmp + m->d;
    layer_norm(x, h, m->lnog, m->lnob, m->d);
    linear(h, lg, m->wcls, m->bcls, m->d, m->ncls);
    float mx = lg[0];
    for (int i = 1; i < m->ncls; i++) mx = lg[i] > mx ? lg[i] : mx;
    double s = 0;
    for (int i = 0; i < m->ncls; i++) s += exp(lg[i] - mx);
    float lse = mx + (float)log(s);
    if (c->out_n < c->out_max) {
        for (int i = 0; i < m->ncls; i++) c->out_lp[c->out_n * m->ncls + i] = lg[i] - lse;
        float k = 0.f;
        if (m->has_key) linear(h, &k, m->wkey, m->bkey, m->d, 1);
        if (c->out_key) c->out_key[c->out_n] = k;
        c->out_n++;
    }
    c->nout++;
}

/* a new input frame x for layer l (or the output when l == layers) */
static void feed(dcws_chan *c, int l, const float *x);
static void feed_inner(dcws_chan *c, int l, const float *x);

/* frames of the whole stream in layer l's own frames (known once ended) */
static long total_l(const dcws_chan *c, int l) { return c->m->L[l].rate == 2 ? (c->total + 1) / 2 : c->total; }

/* rate 2: merge the pair (2i, 2i+1) of full-rate frames (b == NULL: the last odd frame with zeros) */
static void merge(dcws_chan *c, int l, const float *a, const float *b) {
    const dcws_model *m = c->m;
    layer_s *s = &c->S[l];
    int d = m->d;
    float cat[1024], *z = R(s->z, m->cap, d, s->npair);
    memcpy(cat, a, sizeof(float) * d);
    if (b) memcpy(cat + d, b, sizeof(float) * d); else memset(cat + d, 0, sizeof(float) * d);
    linear(cat, z, m->L[l].wdn, m->L[l].bdn, 2 * d, d);
    s->npair++;
    float buf[512];
    memcpy(buf, z, sizeof(float) * d);
    feed_inner(c, l, buf);
}

static int layer_step(dcws_chan *c, int l) {
    const dcws_model *m = c->m;
    layer_s *s = &c->S[l];
    const layer_w *w = &m->L[l];
    int d = m->d, cap = m->cap, dh = d / m->heads, K2 = m->k / 2;
    int prog = 0;
    const long tot = total_l(c, l);
    if (w->rate == 2 && c->ended && s->nfull == c->total && (c->total & 1) && s->npair * 2 < s->nfull) {
        merge(c, l, R(s->xf, cap, d, s->nfull - 1), NULL);       /* the last odd frame pairs with zeros */
        prog = 1;
    }
    /* B: attention for frame nB */
    while (s->nB < s->nA && (s->nA >= s->nB + w->right + 1 || (c->ended && s->nA >= tot))) {
        long t = s->nB;
        long lo = t - w->left > 0 ? t - w->left : 0;
        long hi = t + w->right < s->nA - 1 ? t + w->right : s->nA - 1;
        float *att = c->tmp, *sc = c->tmp + d, *o = sc + (w->left + w->right + 1);
        const float *q = R(s->qkv, cap, 3 * d, t);
        float scale = 1.f / sqrtf((float)dh);
        for (int h = 0; h < m->heads; h++) {
            float mx = -1e30f;
            for (long u = lo; u <= hi; u++) {
                const float *k = R(s->qkv, cap, 3 * d, u) + d + h * dh;
                float a = 0.f;
                for (int i = 0; i < dh; i++) a += q[h * dh + i] * k[i];
                long off = u - t;
                if (off > m->rel_max) off = m->rel_max;
                if (off < -m->rel_max) off = -m->rel_max;
                a = a * scale + w->rel[h * (2 * m->rel_max + 1) + off + m->rel_max];
                sc[u - lo] = a;
                if (a > mx) mx = a;
            }
            double z = 0;
            for (long u = lo; u <= hi; u++) z += (sc[u - lo] = expf(sc[u - lo] - mx));
            for (int i = 0; i < dh; i++) att[h * dh + i] = 0.f;
            for (long u = lo; u <= hi; u++) {
                const float *v = R(s->qkv, cap, 3 * d, u) + 2 * d + h * dh;
                float p = (float)(sc[u - lo] / z);
                for (int i = 0; i < dh; i++) att[h * dh + i] += p * v[i];
            }
        }
        float *x2 = R(s->x2, cap, d, t);
        linear(att, o, w->wo, w->bo, d, d);
        const float *x1 = R(s->x1, cap, d, t);
        for (int i = 0; i < d; i++) x2[i] = x1[i] + o[i];
        float *n = o + d, *pi = n + d;
        layer_norm(x2, n, w->lncg, w->lncb, d);
        linear(n, pi, w->wpi, w->bpi, d, 2 * d);
        float *g = R(s->g, cap, d, t);
        for (int i = 0; i < d; i++) g[i] = pi[i] * sigm(pi[d + i]);
        s->nB++;
        prog = 1;
    }
    /* C: conv module rest, FFN2, final LN -> next layer */
    while (s->nC < s->nB && (s->nB >= s->nC + K2 + 1 || (c->ended && s->nB >= tot))) {
        long t = s->nC;
        float *y = c->tmp, *o = y + d, *x = o + d, *ft = x + d;
        for (int i = 0; i < d; i++) {
            float a = w->bdw[i];
            for (int j = 0; j < m->k; j++) {
                long u = t - K2 + j;
                if (u < 0 || u >= s->nB) continue;     /* zero padding outside the stream */
                a += w->wdw[i * m->k + j] * R(s->g, cap, d, u)[i];
            }
            y[i] = silu(a);
        }
        linear(y, o, w->wpo, w->bpo, d, d);
        const float *x2 = R(s->x2, cap, d, t);
        for (int i = 0; i < d; i++) x[i] = x2[i] + o[i];
        ffn_half(m, &w->f2, x, ft);
        float *out = y;                                 /* y is free now */
        layer_norm(x, out, w->lnfg, w->lnfb, d);
        s->nC++;
        prog = 1;
        float buf[512];
        memcpy(buf, out, sizeof(float) * d);
        if (w->rate == 1) {
            feed(c, l + 1, buf);
            continue;
        }
        const float *z = R(s->z, cap, d, t);                 /* the change, added to both frames of the pair */
        for (int i = 0; i < d; i++) buf[i] -= z[i];
        for (long u = 2 * t; u < 2 * t + 2 && u < s->nfull; u++) {
            float o2[512];
            const float *xf = R(s->xf, cap, d, u);
            for (int i = 0; i < d; i++) o2[i] = xf[i] + buf[i];
            feed(c, l + 1, o2);
        }
    }
    return prog;
}

static void feed(dcws_chan *c, int l, const float *x) {
    const dcws_model *m = c->m;
    if (l == m->layers) {
        emit(c, x);
        return;
    }
    if (m->L[l].rate == 2) {
        layer_s *s = &c->S[l];
        memcpy(R(s->xf, m->cap, m->d, s->nfull), x, sizeof(float) * m->d);
        s->nfull++;
        if (!(s->nfull & 1))
            merge(c, l, R(s->xf, m->cap, m->d, s->nfull - 2), R(s->xf, m->cap, m->d, s->nfull - 1));
        return;
    }
    feed_inner(c, l, x);
}

static void feed_inner(dcws_chan *c, int l, const float *x) {
    const dcws_model *m = c->m;
    layer_s *s = &c->S[l];
    const layer_w *w = &m->L[l];
    int d = m->d, cap = m->cap;
    long t = s->nA;
    float *x1 = R(s->x1, cap, d, t);
    memcpy(x1, x, sizeof(float) * d);
    float *tmp = c->tmp + 4 * d + m->left + m->right + 8;   /* beyond layer_step's scratch use */
    ffn_half(m, &w->f1, x1, tmp);
    float *n = tmp;
    layer_norm(x1, n, w->lnag, w->lnab, d);
    linear(n, R(s->qkv, cap, 3 * d, t), w->wqkv, w->bqkv, d, 3 * d);
    s->nA++;
    s->nin++;
    layer_step(c, l);
}

/* front end: conv1 frame o (needs inputs 2o-1 .. 2o+1), conv2 frame o (needs conv1 o-1 .. o+1) */
static void front_step(dcws_chan *c) {
    const dcws_model *m = c->m;
    int cap = m->cap, wi = m->in_ch * m->nf, w1 = m->c1 * m->f1;
    long t_out = c->ended ? c->total : -1;
    for (;;) {
        int prog = 0;
        long o = c->nc1;
        if ((c->nin >= 2 * o + 2) || (c->ended && o < t_out)) {
            float *y = R(c->c1, cap, w1, o);
            for (int oc = 0; oc < m->c1; oc++)
                for (int fo = 0; fo < m->f1; fo++) {
                    float a = m->bc1[oc];
                    for (int ic = 0; ic < m->in_ch; ic++)
                        for (int kt = 0; kt < 3; kt++) {
                            long ti = 2 * o - 1 + kt;
                            if (ti < 0 || ti >= c->nin) continue;
                            const float *xi = R(c->in, cap, wi, ti) + ic * m->nf;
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
        if (o < c->nc1 && ((c->nc1 >= o + 2) || (c->ended && c->nc1 >= t_out))) {
            int fdim = m->c2 * m->f2;
            float *z = c->tmp + 3000, *x = z + fdim;
            for (int oc = 0; oc < m->c2; oc++)
                for (int fo = 0; fo < m->f2; fo++) {
                    float a = m->bc2[oc];
                    for (int ic = 0; ic < m->c1; ic++)
                        for (int kt = 0; kt < 3; kt++) {
                            long tc = o - 1 + kt;
                            if (tc < 0 || tc >= c->nc1) continue;
                            const float *xi = R(c->c1, cap, w1, tc) + ic * m->f1;
                            for (int kf = 0; kf < 3; kf++) {
                                int fi = 2 * fo - 1 + kf;
                                if (fi < 0 || fi >= m->f1) continue;
                                a += m->wc2[((oc * m->c1 + ic) * 3 + kt) * 3 + kf] * xi[fi];
                            }
                        }
                    z[oc * m->f2 + fo] = a > 0.f ? a : 0.f;
                }
            float buf[512];
            linear(z, x, m->wp, m->bp, fdim, m->d);
            layer_norm(x, buf, m->lnig, m->lnib, m->d);
            c->nfe++;
            prog = 1;
            feed(c, 0, buf);
        }
        if (!prog) break;
    }
}

static void drain(dcws_chan *c) {
    front_step(c);
    for (int again = 1; again;) {
        again = 0;
        for (int l = 0; l < c->m->layers; l++) again |= layer_step(c, l);
    }
}

/* ---- public interface ---- */

DCWS_API dcws_model *dcws_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *raw = malloc(sz);
    if (fread(raw, 1, sz, f) != (size_t)sz) { fclose(f); free(raw); return NULL; }
    fclose(f);
    int32_t ver, h[16];
    if (sz < 72 || memcmp(raw, "DCWS", 4)) { free(raw); return NULL; }
    memcpy(&ver, raw + 4, 4);
    memcpy(h, raw + 8, 64);
    if (ver != 2) { free(raw); return NULL; }
    dcws_model *m = calloc(1, sizeof *m);
    m->d = h[0]; m->ff = h[1]; m->heads = h[2]; m->layers = h[3]; m->k = h[4]; m->left = h[5]; m->right = h[6];
    m->rel_max = h[7]; m->in_ch = h[8]; m->c1 = h[9]; m->c2 = h[10]; m->ncls = h[11]; m->has_key = h[12];
    m->nf = h[13];
    m->f1 = (m->nf - 1) / 2 + 1;
    m->f2 = (m->f1 - 1) / 2 + 1;
    int need = m->left + m->right + m->k + 16;
    for (m->cap = 16; m->cap < need; m->cap *= 2) {}
    if (m->d > 512 || m->c2 * m->f2 > 512) { free(raw); free(m); return NULL; }
    /* copy the float payload aligned; walk it with expected counts */
    size_t nfl = (sz - 72) / 4;
    m->data = malloc(nfl * sizeof(float));
    const char *p = raw + 72, *end = raw + sz;
    float *dst = m->data;
    int bad = 0;
#define TAKE(ptr, cnt) do { int32_t n_ = -1; if (!bad && p + 4 <= end) { memcpy(&n_, p, 4); p += 4; } \
        if (bad || n_ != (cnt) || p + 4 * (size_t)n_ > end) { bad = 1; } \
        else { memcpy(dst, p, 4 * (size_t)n_); (ptr) = dst; dst += n_; p += 4 * (size_t)n_; } } while (0)
    int d = m->d, ff = m->ff, R2 = 2 * m->rel_max + 1;
    do {
        TAKE(m->wc1, m->c1 * m->in_ch * 9); TAKE(m->bc1, m->c1);
        TAKE(m->wc2, m->c2 * m->c1 * 9); TAKE(m->bc2, m->c2);
        TAKE(m->wp, d * m->c2 * m->f2); TAKE(m->bp, d); TAKE(m->lnig, d); TAKE(m->lnib, d);
        m->L = calloc(m->layers, sizeof(layer_w));
        for (int l = 0; l < m->layers && !bad; l++) {
            layer_w *w = &m->L[l];
            w->rate = 1;
            if (h[15]) {                                   /* multirate: the layer's rate (+ pair projection) */
                const float *r_;
                TAKE(r_, 1);
                if (bad) break;
                w->rate = (int)r_[0];
                if (w->rate != 1 && w->rate != 2) { bad = 1; break; }
                if (w->rate == 2) { TAKE(w->wdn, 2 * d * d); TAKE(w->bdn, d); }
            }
            w->left = (m->left + w->rate - 1) / w->rate;
            w->right = (m->right + w->rate - 1) / w->rate;
            TAKE(w->f1.ln1g, d); TAKE(w->f1.ln1b, d); TAKE(w->f1.w1, ff * d); TAKE(w->f1.b1, ff);
            TAKE(w->f1.w2, d * ff); TAKE(w->f1.b2, d);
            TAKE(w->lnag, d); TAKE(w->lnab, d); TAKE(w->wqkv, 3 * d * d); TAKE(w->bqkv, 3 * d);
            TAKE(w->wo, d * d); TAKE(w->bo, d); TAKE(w->rel, m->heads * R2);
            TAKE(w->lncg, d); TAKE(w->lncb, d); TAKE(w->wpi, 2 * d * d); TAKE(w->bpi, 2 * d);
            TAKE(w->wdw, d * m->k); TAKE(w->bdw, d); TAKE(w->wpo, d * d); TAKE(w->bpo, d);
            TAKE(w->f2.ln1g, d); TAKE(w->f2.ln1b, d); TAKE(w->f2.w1, ff * d); TAKE(w->f2.b1, ff);
            TAKE(w->f2.w2, d * ff); TAKE(w->f2.b2, d);
            TAKE(w->lnfg, d); TAKE(w->lnfb, d);
        }
        if (bad) break;
        TAKE(m->lnog, d); TAKE(m->lnob, d); TAKE(m->wcls, m->ncls * d); TAKE(m->bcls, m->ncls);
        if (m->has_key) { TAKE(m->wkey, d * m->has_key); TAKE(m->bkey, m->has_key); }   /* key-down first (of 1 or 4) */
        if (h[14]) { const float *norm_; TAKE(norm_, 8); (void)norm_; }   /* running-norm parameters: unused here */
    } while (0);
#undef TAKE
    free(raw);
    if (bad || p != end) { free(m->data); free(m->L); free(m); return NULL; }
    return m;
}

DCWS_API void dcws_free(dcws_model *m) {
    if (!m) return;
    free(m->data);
    free(m->L);
    free(m);
}

DCWS_API void dcws_info(const dcws_model *m, int *out) {
    int v[8] = {m->d, m->layers, m->left, m->right, m->k, m->ncls, m->has_key, m->cap};
    memcpy(out, v, sizeof v);
}

DCWS_API dcws_chan *dcws_open(const dcws_model *m) {
    dcws_chan *c = calloc(1, sizeof *c);
    c->m = m;
    c->in = calloc((size_t)m->cap * m->in_ch * m->nf, sizeof(float));
    c->c1 = calloc((size_t)m->cap * m->c1 * m->f1, sizeof(float));
    c->S = calloc(m->layers, sizeof(layer_s));
    for (int l = 0; l < m->layers; l++) {
        c->S[l].x1 = calloc((size_t)m->cap * m->d, sizeof(float));
        c->S[l].qkv = calloc((size_t)m->cap * 3 * m->d, sizeof(float));
        c->S[l].x2 = calloc((size_t)m->cap * m->d, sizeof(float));
        c->S[l].g = calloc((size_t)m->cap * m->d, sizeof(float));
        if (m->L[l].rate == 2) {
            c->S[l].xf = calloc((size_t)m->cap * m->d, sizeof(float));
            c->S[l].z = calloc((size_t)m->cap * m->d, sizeof(float));
        }
    }
    c->tmp = calloc(8192 + 8 * (size_t)(m->d + m->ff) + m->left + m->right, sizeof(float));
    return c;
}

DCWS_API void dcws_close(dcws_chan *c) {
    if (!c) return;
    for (int l = 0; l < c->m->layers; l++) {
        free(c->S[l].x1); free(c->S[l].qkv); free(c->S[l].x2); free(c->S[l].g);
        free(c->S[l].xf); free(c->S[l].z);
    }
    free(c->S); free(c->in); free(c->c1); free(c->tmp);
    free(c);
}

/* feats [frames][in_ch][nf] -> returns output frames written to logp [n][ncls], key [n] (at most max_out) */
DCWS_API long dcws_push(dcws_chan *c, const float *feats, long frames, float *logp, float *key, long max_out) {
    const dcws_model *m = c->m;
    int wi = m->in_ch * m->nf;
    c->out_lp = logp; c->out_key = key; c->out_n = 0; c->out_max = max_out;
    if (c->ended) return 0;
    for (long i = 0; i < frames; i++) {
        memcpy(R(c->in, m->cap, wi, c->nin), feats + i * wi, sizeof(float) * wi);
        c->nin++;
        drain(c);
    }
    return c->out_n;
}

/* end of the stream: the remaining frames */
DCWS_API long dcws_flush(dcws_chan *c, float *logp, float *key, long max_out) {
    c->out_lp = logp; c->out_key = key; c->out_n = 0; c->out_max = max_out;
    if (c->ended || c->nin == 0) return 0;
    c->ended = 1;
    c->total = (c->nin - 1) / 2 + 1;
    drain(c);
    return c->out_n;
}
