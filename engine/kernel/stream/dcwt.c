/* SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE) */
/* Stream-native text decoding of the streaming kernel's output (libdcws: per frame 42 CTC log-probabilities and
 * a key-down logit): the live decoder's last stage. Port of subnoise/stream_text.py (the reference: same rules,
 * same text; tests/test_stream_text.py checks both on real model output), which reproduces the evaluation's
 * stitcher decoding of one stream exactly:
 *  - dilation: each character class takes the max of its log-prob over frames t-1..t+1 (blank: its own), then a
 *    log-softmax; one frame of look-ahead;
 *  - greedy CTC: argmax per frame, runs merged, blank separates; the model's space class separates words;
 *  - word gap: a blank run between two characters becomes a space when (rule "blank") it lasts >= word_gap_s or
 *    (rule "silence") it holds >= silence_s of consecutive key-up frames (key-down probability < 0.5);
 *  - word gate (0 = off): a word prints when one of its characters reaches word_gate (max dilated posterior over its
 *    span) or a confident character of any word ends within word_gate_ctx_s of its span; decided once the stream is
 *    past the word's end + context, or at flush.
 *  - calibration (dcwt_set_bias; default 0 = off): space_bias / blank_bias are added to the space / blank
 *    posteriors for the argmax only; the spans' confidences (the word gate, the events) stay unbiased.
 * Text delay: without the gate a character leaves when its span closes (one frame after its last frame + one frame
 * of look-ahead); with the gate when its word is decided.
 *
 * Auxiliary heads (dcwt_push_aux: + per frame the logits truncated start, truncated end, run together, as libdcws's
 * dcws_push_multi_aux): characters leave with their word; a junction reading run together (mean probability > 0.5
 * over its frames) joins the characters into one tag, <AR>; the stream's first word gets a leading '~' (truncated-
 * start probability over its frames from the stream's start > 0.5), a word still open at the flush a trailing '~'
 * (truncated-end probability over its frames to the stream's end). As subnoise/stream_text.py (the reference).
 *
 * API: dcwt_open(cfg) -> state (NULL: out of memory); dcwt_push(state, logp [n][42], key [n], n) and
 * dcwt_flush(state) return the number of bytes of new text (-1: out of memory), read by dcwt_text(state)
 * (NUL-terminated, valid until the next call); dcwt_set_bias(state, space_bias, blank_bias) before the first push;
 * dcwt_close(state). One state per channel; no global state.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define DCWT_API __attribute__((visibility("default")))
#define NCLS 42
#define BLANK 41
#define SPACE 40
#define MAX_WORD 64

static const char CHARS[] = ",./0123456789?ABCDEFGHIJKLMNOPQRSTUVWXYZ ";

/* a decided word (word path: gate or aux on; docs/DECODER_OUTPUT_CONTRACT.md section 4) */
typedef struct {
    long first_frame, last_frame;            /* output frames of its first / last character */
    float conf_mean, conf_min;               /* its characters' max dilated posteriors */
    int truncated_start, truncated_end;      /* aux: the stream's first / an open last word read truncated */
    int printed;                             /* the word gate let it through */
    int njoins;
    int joins[MAX_WORD];                     /* indices of characters run together with the previous one */
    char text[3 * MAX_WORD + 1];             /* characters and run-together tags, no '~' */
} dcwt_event;

typedef struct { int cls; long start, end; double conf; } span;

typedef struct {
    int silence;                 /* gap rule: 0 blank, 1 silence */
    long gap_frames, sil_frames, ctx;
    int gated;
    double lg;                   /* log(word_gate) */
    double space_bias, blank_bias;   /* calibration of the argmax (0: off) */
    long t;                      /* frames decoded */
    float prev[NCLS], cur[NCLS], cur_k;
    int have_prev, have_cur;
    int sym;                     /* current run's symbol, -1 none */
    span open; int has_open;
    int last;                    /* 0 none, 1 char, 2 space */
    long blank_run, keyup_run, keyup_best;
    span *sp; long nsp, capsp;   /* closed spans not yet printed (gate): words in order */
    long *wend; char *wspaced; long nw, capw, capws;   /* pending words: end index into sp, followed by a space */
    char *wlast; long capwl;                            /* aux: the word was open at the flush */
    int auxm, first_done;                               /* aux mode; the stream's first word decided */
    double *aux; long naux, capaux, aux_off;            /* aux: per frame 3 probabilities, frames aux_off .. */
    long word0;                  /* sp index where the open word starts */
    long *conf; long nconf, capconf;            /* end frames of confident characters */
    int out_any, space_due;
    char *buf; long nbuf, capbuf;
    dcwt_event *ev; long nev, capev;                    /* word events of the current call */
    struct beam *bm;                                    /* the grammar beam (dcwt_set_beam), NULL: greedy */
} dcwt;

static int grow(void **p, long *cap, long need, size_t el) {
    if (need <= *cap) return 0;
    long c = *cap ? *cap : 64;
    while (c < need) c *= 2;
    void *q = realloc(*p, c * el);
    if (!q) return -1;
    *p = q; *cap = c;
    return 0;
}

static int put(dcwt *s, char ch) {
    if (grow((void **)&s->buf, &s->capbuf, s->nbuf + 2, 1)) return -1;
    s->buf[s->nbuf++] = ch;
    s->buf[s->nbuf] = 0;
    return 0;
}

static int emit_char(dcwt *s, int cls) {
    if (s->space_due && s->out_any && put(s, ' ')) return -1;
    s->out_any = 1; s->space_due = 0;
    return put(s, CHARS[cls]);
}

static int push_word(dcwt *s, int spaced) {
    if (grow((void **)&s->wend, &s->capw, s->nw + 1, sizeof(long)) ||
        grow((void **)&s->wspaced, &s->capws, s->nw + 1, 1) ||
        grow((void **)&s->wlast, &s->capwl, s->nw + 1, 1)) return -1;
    s->wend[s->nw] = s->nsp; s->wspaced[s->nw] = (char)spaced; s->wlast[s->nw] = 0; s->nw++;
    s->word0 = s->nsp;
    return 0;
}

static int close_span(dcwt *s) {
    if (!s->has_open) return 0;
    span sp = s->open;
    s->has_open = 0;
    if (!s->gated && !s->auxm) return emit_char(s, sp.cls);
    if (s->gated && sp.conf >= s->lg) {
        if (grow((void **)&s->conf, &s->capconf, s->nconf + 1, sizeof(long))) return -1;
        s->conf[s->nconf++] = sp.end;
    }
    if (grow((void **)&s->sp, &s->capsp, s->nsp + 1, sizeof(span))) return -1;
    s->sp[s->nsp++] = sp;
    if (s->nsp - s->word0 >= MAX_WORD) return push_word(s, 0);
    return 0;
}

static int close_word(dcwt *s) {
    if (!s->gated && !s->auxm) { s->space_due = s->space_due || s->out_any; return 0; }
    if (s->nsp > s->word0) return push_word(s, 1);
    if (s->nw && !s->wspaced[s->nw - 1]) s->wspaced[s->nw - 1] = 1;
    return 0;
}

/* mean aux probability j over frames i0 .. i1 (absolute) */
static double aux_mean(const dcwt *s, long i0, long i1, int j) {
    double z = 0.0;
    for (long f = i0; f <= i1; f++) z += s->aux[(f - s->aux_off) * 3 + j];
    return z / (double)(i1 - i0 + 1);
}

/* a decided word's event: text with run-together tags (aux), joins, truncation (stream_text.StreamText._word_parts) */
static void build_word(const dcwt *s, long a, long b, int first, int last, dcwt_event *e) {
    int n = 0;
    e->njoins = 0;
    e->truncated_start = e->truncated_end = 0;
    double cs = 0.0, cm = 1.0;
    for (long q = a; q < b; q++) {
        const double c = exp(s->sp[q].conf);
        cs += c;
        if (c < cm) cm = c;
    }
    e->conf_mean = (float)(cs / (double)(b - a));
    e->conf_min = (float)cm;
    e->first_frame = s->sp[a].start;
    e->last_frame = s->sp[b - 1].end;
    if (!s->auxm) {
        for (long q = a; q < b; q++) e->text[n++] = CHARS[s->sp[q].cls];
        e->text[n] = 0;
        return;
    }
    long i = a;
    while (i < b) {
        long k = i;                                   /* the run i .. k joined at every junction */
        while (k + 1 < b) {
            long g0 = s->sp[k].end + 1, g1 = s->sp[k + 1].start - 1;
            if (g1 < g0) { g0 = s->sp[k].end; g1 = s->sp[k + 1].start; }
            if (!(aux_mean(s, g0, g1, 2) > 0.5)) break;
            k++;
            e->joins[e->njoins++] = (int)(k - a);
        }
        if (k > i) e->text[n++] = '<';
        for (long q = i; q <= k; q++) e->text[n++] = CHARS[s->sp[q].cls];
        if (k > i) e->text[n++] = '>';
        i = k + 1;
    }
    e->text[n] = 0;
    e->truncated_start = first && aux_mean(s, 0, s->sp[b - 1].end, 0) > 0.5;
    e->truncated_end = last && aux_mean(s, s->sp[a].start, s->aux_off + s->naux - 1, 1) > 0.5;
}

static int decide(dcwt *s, long now, int final) {
    long k = 0, a = 0;                       /* words decided; their first span */
    for (; k < s->nw; k++) {
        const long b = s->wend[k];           /* spans a..b-1 */
        const long end = s->sp[b - 1].end, start = s->sp[a].start;
        if (s->gated && !final && now <= end + s->ctx) break;
        int ok = !s->gated;
        for (long i = a; i < b && !ok; i++) ok = s->sp[i].conf >= s->lg;
        if (!ok && s->ctx)
            for (long i = 0; i < s->nconf && !ok; i++) ok = s->conf[i] >= start - s->ctx && s->conf[i] <= end + s->ctx;
        if (grow((void **)&s->ev, &s->capev, s->nev + 1, sizeof(dcwt_event))) return -1;
        dcwt_event *e = &s->ev[s->nev++];
        build_word(s, a, b, !s->first_done, s->wlast[k], e);
        e->printed = ok;
        if (ok) {
            if (s->space_due && s->out_any && put(s, ' ')) return -1;
            if (e->truncated_start && put(s, '~')) return -1;
            for (const char *c = e->text; *c; c++) if (put(s, *c)) return -1;
            if (e->truncated_end && put(s, '~')) return -1;
            s->out_any = 1; s->space_due = 0;
        }
        s->first_done = 1;
        if (s->wspaced[k]) s->space_due = 1;
        a = b;
    }
    if (k) {                                 /* drop the decided words */
        memmove(s->sp, s->sp + a, (s->nsp - a) * sizeof(span));
        s->nsp -= a; s->word0 -= a;
        for (long i = k; i < s->nw; i++) {
            s->wend[i - k] = s->wend[i] - a; s->wspaced[i - k] = s->wspaced[i]; s->wlast[i - k] = s->wlast[i];
        }
        s->nw -= k;
    }
    if (s->nconf) {                          /* keep the confident ends a later decision can still use */
        const long first = s->nsp ? s->sp[0].start : s->has_open ? s->open.start : now;
        long j = 0;
        for (long i = 0; i < s->nconf; i++) if (s->conf[i] >= first - s->ctx) s->conf[j++] = s->conf[i];
        s->nconf = j;
    }
    if (s->auxm && s->first_done) {             /* aux frames no later decision reads */
        long keep = s->nsp ? s->sp[0].start : s->has_open ? s->open.start : s->t - 2;
        if (keep > s->t - 2) keep = s->t - 2;
        if (keep > s->aux_off) {
            long drop = keep - s->aux_off;
            if (drop > s->naux) drop = s->naux;
            memmove(s->aux, s->aux + drop * 3, (size_t)(s->naux - drop) * 3 * sizeof(double));
            s->naux -= drop; s->aux_off += drop;
        }
    }
    return 0;
}

static void reset_gap(dcwt *s) { s->blank_run = s->keyup_run = s->keyup_best = 0; }

/* frame s->t's dilated log-probs d (each character class the max of its raw log-prob over frames t-1..t+1, blank its
 * own, then a log-softmax): raw log-probs b, neighbours a / c (NULL at the stream edges) */
static void dilate(const float *a, const float *b, const float *c, double *d) {
    double m = -INFINITY, z = 0.0;
    for (int j = 0; j < NCLS; j++) {
        double v = b[j];
        if (j != BLANK) {
            if (a && a[j] > v) v = a[j];
            if (c && c[j] > v) v = c[j];
        }
        d[j] = v;
        if (v > m) m = v;
    }
    for (int j = 0; j < NCLS; j++) z += exp(d[j] - m);
    const double lz = m + log(z);
    for (int j = 0; j < NCLS; j++) d[j] -= lz;
}

static int apply(dcwt *s, const double *d, int best, int keyup);
struct beam;
static void beam_free(struct beam *b);
static int beam_frame(dcwt *s, const double *d, int keyup);

/* frame s->t: raw log-probs b, neighbours a / c (NULL at the stream edges), key-down logit k */
static int frame(dcwt *s, const float *a, const float *b, const float *c, float k) {
    double d[NCLS];
    dilate(a, b, c, d);
    if (s->bm) return beam_frame(s, d, k < 0.f);
    int best = 0;
    if (s->space_bias == 0.0 && s->blank_bias == 0.0) {
        for (int j = 1; j < NCLS; j++) if (d[j] > d[best]) best = j;
    } else {                                 /* calibrated read; d (the confidences) unbiased */
        double r[NCLS];
        memcpy(r, d, sizeof r);
        r[SPACE] += s->space_bias; r[BLANK] += s->blank_bias;
        for (int j = 1; j < NCLS; j++) if (r[j] > r[best]) best = j;
    }
    return apply(s, d, best, k < 0.f);
}

/* the chosen symbol `best` of frame s->t (d: its dilated, unbiased log-probs; keyup: key-down probability < 0.5) */
static int apply(dcwt *s, const double *d, int best, int keyup) {
    const long t = s->t++;
    if (best == BLANK) {
        if (close_span(s)) return -1;
        s->sym = -1;
        s->blank_run++;
        s->keyup_run = keyup ? s->keyup_run + 1 : 0;
        if (s->keyup_run > s->keyup_best) s->keyup_best = s->keyup_run;
        return 0;
    }
    if (best == s->sym && s->has_open) {
        s->open.end = t;
        if (d[best] > s->open.conf) s->open.conf = d[best];
        reset_gap(s);
        return 0;
    }
    if (close_span(s)) return -1;
    if (best == SPACE) {
        if (s->sym != SPACE) { if (close_word(s)) return -1; s->last = 2; }
        s->sym = best;
        reset_gap(s);
        return 0;
    }
    if (s->last == 1 && s->sym == -1) {
        const int gap = s->silence ? s->keyup_best >= s->sil_frames : s->blank_run >= s->gap_frames;
        if (gap && close_word(s)) return -1;
    }
    s->sym = best;
    s->open.cls = best; s->open.start = s->open.end = t; s->open.conf = d[best];
    s->has_open = 1;
    s->last = 1;
    reset_gap(s);
    return 0;
}

/* gap_rule: 0 blank (word_gap_s), 1 silence (silence_s); word_gate 0: off. Deployed decode (models with the key-state
 * head; subnoise.eval.stitch RELEASE): gap_rule 1, silence_s 0.7, word_gate 0.5, word_gate_ctx_s 3, then
 * dcwt_set_bias(s, -0.5, -1). e04 (no key head): gap_rule 0, word_gap_s 2.01. */
DCWT_API dcwt *dcwt_open(int gap_rule, double word_gap_s, double silence_s, double word_gate, double word_gate_ctx_s) {
    const double fps = 3200.0 / 96.0;
    dcwt *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->silence = gap_rule == 1;
    s->gap_frames = isfinite(word_gap_s) ? (long)ceil(word_gap_s * fps - 1e-9) : (1L << 30);
    /* rounding half to even, as Python's round() in the reference */
    s->sil_frames = (long)nearbyint(silence_s * fps); if (s->sil_frames < 1) s->sil_frames = 1;
    s->gated = word_gate > 0;
    s->lg = s->gated ? log(word_gate) : 0.0;
    s->ctx = word_gate_ctx_s > 0 ? (long)nearbyint(word_gate_ctx_s * fps) : 0;
    s->sym = -1;
    if (grow((void **)&s->buf, &s->capbuf, 256, 1)) { free(s); return NULL; }
    s->buf[0] = 0;
    return s;
}

/* the argmax calibration (StitchCfg space_bias / blank_bias): before the first push */
DCWT_API void dcwt_set_bias(dcwt *s, double space_bias, double blank_bias) {
    s->space_bias = space_bias; s->blank_bias = blank_bias;
}

DCWT_API void dcwt_close(dcwt *s) {
    if (!s) return;
    free(s->sp); free(s->wend); free(s->wspaced); free(s->wlast); free(s->aux); free(s->ev); free(s->conf); free(s->buf);
    beam_free(s->bm);
    free(s);
}

static long push_frames(dcwt *s, const float *logp, const float *key, long n);

DCWT_API long dcwt_push(dcwt *s, const float *logp, const float *key, long n) {
    if (s->auxm) return -1;                  /* a stream started with aux takes aux on every push */
    return push_frames(s, logp, key, n);
}

/* as dcwt_push, plus aux [n][3]: the logits truncated start, truncated end, run together; from the stream's first
 * push on (returns -1 when the stream already started without) */
DCWT_API long dcwt_push_aux(dcwt *s, const float *logp, const float *key, const float *aux, long n) {
    if (!s->auxm) {
        if (s->t || s->have_cur) return -1;
        s->auxm = 1;
    }
    if (grow((void **)&s->aux, &s->capaux, (s->naux + n) * 3, sizeof(double))) return -1;
    for (long i = 0; i < 3 * n; i++) s->aux[s->naux * 3 + i] = 1.0 / (1.0 + exp(-(double)aux[i]));
    s->naux += n;
    return push_frames(s, logp, key, n);
}

static long push_frames(dcwt *s, const float *logp, const float *key, long n) {
    s->nbuf = 0; s->buf[0] = 0; s->nev = 0;
    for (long i = 0; i < n; i++) {
        const float *lp = logp + i * NCLS;
        if (s->have_cur) {
            if (frame(s, s->have_prev ? s->prev : NULL, s->cur, lp, s->cur_k)) return -1;
            if ((s->gated || s->auxm) && decide(s, s->t - 1, 0)) return -1;
        }
        if (s->have_cur) { memcpy(s->prev, s->cur, sizeof s->cur); s->have_prev = 1; }
        memcpy(s->cur, lp, sizeof s->cur);
        s->cur_k = key[i];
        s->have_cur = 1;
    }
    return s->nbuf;
}

static int beam_finish(dcwt *s);

DCWT_API long dcwt_flush(dcwt *s) {
    s->nbuf = 0; s->buf[0] = 0; s->nev = 0;
    if (s->have_cur) {
        if (frame(s, s->have_prev ? s->prev : NULL, s->cur, NULL, s->cur_k)) return -1;
        s->have_cur = 0;
    }
    if (s->bm && beam_finish(s)) return -1;
    s->have_prev = 0;                        /* frames pushed after a flush start a new stream edge */
    if (close_span(s)) return -1;
    const int open_at_flush = s->nsp > s->word0;
    if (close_word(s)) return -1;
    if (s->auxm && open_at_flush && s->nw) s->wlast[s->nw - 1] = 1;   /* the last word: no word gap after it */
    if ((s->gated || s->auxm) && decide(s, 1L << 60, 1)) return -1;
    return s->nbuf;
}

DCWT_API const char *dcwt_text(const dcwt *s) { return s->buf; }

/* the word events of the latest push / flush (valid until the next call; word path only: gate or aux on) */
DCWT_API const dcwt_event *dcwt_events(const dcwt *s, long *n) { *n = s->nev; return s->ev; }
DCWT_API long dcwt_event_size(void) { return (long)sizeof(dcwt_event); }

/* ======================================================================================================================
 * Grammar beam (docs/GRAMMAR_BEAM.md; dcwt_set_beam). The greedy choice of a frame's symbol is replaced by a beam of
 * hypotheses (a Viterbi-style token-passing beam over the CTC symbols of the same dilated, biased log-probabilities);
 * each closed word is scored by a word-class grammar (dcwg) and, for call-shaped words, by dictionary tiers and a
 * per-track memory of recent calls (dcwm), those priors capped at `delta` nats per word so that they never override
 * more than delta of acoustic evidence. Frames every hypothesis agrees on are committed to the ordinary dcwt stage
 * (apply: gap rules, word gate, events unchanged); when they disagree longer than the delay bound, the best is
 * committed. Width 1 without a grammar reproduces the greedy decoder exactly (same symbols, same tie order).
 * ==================================================================================================================== */
#include <stdint.h>
#include <stdio.h>

enum { GC_BOS, GC_PROC, GC_REPORT, GC_NUM, GC_CALL, GC_WORD, GC_NONWORD, GC_N };
static const char *GC_NAMES[GC_N] = { "BOS", "PROC", "REPORT", "NUM", "CALL", "WORD", "NONWORD" };

#define BMAX 64
#define HMAX 1024                 /* frames of history per hypothesis: the delay bound stays below it */
#define WMAX 24                   /* open-word characters the grammar sees (longer: NONWORD) */

typedef struct { char **key; unsigned char *val; long cap, n; } strset;   /* open addressing, val: tier / class */

static uint64_t hstr(const char *w) { uint64_t h = 1469598103934665603ULL; while (*w) h = (h ^ (unsigned char)*w++) * 1099511628211ULL; return h; }

static int set_put(strset *S, const char *w, unsigned char v) {
    if ((S->n + 1) * 2 > S->cap) {                        /* grow, rehash */
        long nc = S->cap ? S->cap * 2 : 1024;
        char **nk = calloc(nc, sizeof *nk); unsigned char *nv = calloc(nc, 1);
        if (!nk || !nv) { free(nk); free(nv); return -1; }
        for (long i = 0; i < S->cap; i++) if (S->key[i]) {
            long j = (long)(hstr(S->key[i]) & (uint64_t)(nc - 1));
            while (nk[j]) j = (j + 1) & (nc - 1);
            nk[j] = S->key[i]; nv[j] = S->val[i];
        }
        free(S->key); free(S->val); S->key = nk; S->val = nv; S->cap = nc;
    }
    long j = (long)(hstr(w) & (uint64_t)(S->cap - 1));
    while (S->key[j]) { if (!strcmp(S->key[j], w)) { if (v < S->val[j]) S->val[j] = v; return 0; } j = (j + 1) & (S->cap - 1); }
    S->key[j] = strdup(w); if (!S->key[j]) return -1;
    S->val[j] = v; S->n++;
    return 0;
}

static int set_get(const strset *S, const char *w) {      /* value, or -1 */
    if (!S->cap) return -1;
    long j = (long)(hstr(w) & (uint64_t)(S->cap - 1));
    while (S->key[j]) { if (!strcmp(S->key[j], w)) return S->val[j]; j = (j + 1) & (S->cap - 1); }
    return -1;
}

static void set_free(strset *S) { for (long i = 0; i < S->cap; i++) free(S->key[i]); free(S->key); free(S->val); }

typedef struct dcwg {
    double bigram[GC_N][GC_N];    /* log P(class | previous class), 0 = neutral */
    double lw, lb;                /* grammar weight, per-word boundary bonus */
    double tier[4];               /* call prior by dictionary tier (index 0 A, 1 B, 2 C) */
    double mu, delta, prune;      /* memory bonus, the priors' cap per word (nats), candidate pruning (nats) */
    int letters;                  /* 0 (default): boundaries only -- every frame keeps the greedy symbol, except that
                                   * a blank may become a space and a space a blank (within prune); 1: any class
                                   * within prune (the grammar may then choose letters too: docs/GRAMMAR_BEAM.md 2b) */
    strset words;                 /* val: class (PROC, REPORT, NUM, WORD) */
    strset wpre;                  /* every prefix of those words (the open word can still become one) */
    strset dict;                  /* val: tier 0.. */
} dcwg;

typedef struct dcwm { char (*w)[WMAX + 1]; int cap, n, next; } dcwm;   /* a ring of recent calls (one per track) */

/* call shape (scripts/eval_falsetext.py CALL_RE): [pre/]core[/suf], core = (L|LL|LD|DL) D{1,4} L{1,4} */
static int isU(char c) { return c >= 'A' && c <= 'Z'; }
static int isD(char c) { return c >= '0' && c <= '9'; }
static int call_core(const char *p, int n) {
    for (int o = 0; o < 4; o++) {
        int k;
        if (o == 0) { if (n < 1 || !isU(p[0])) continue; k = 1; }
        else if (o == 1) { if (n < 2 || !isU(p[0]) || !isU(p[1])) continue; k = 2; }
        else if (o == 2) { if (n < 2 || !isU(p[0]) || !isD(p[1])) continue; k = 2; }
        else { if (n < 2 || !isD(p[0]) || !isU(p[1])) continue; k = 2; }
        int d = 0; while (k + d < n && isD(p[k + d])) d++;
        if (d < 1 || d > 4) continue;
        int l = 0; while (k + d + l < n && isU(p[k + d + l])) l++;
        if (l >= 1 && l <= 4 && k + d + l == n) return 1;
    }
    return 0;
}
static int alnum14(const char *p, int n) { if (n < 1 || n > 4) return 0; for (int i = 0; i < n; i++) if (!isU(p[i]) && !isD(p[i])) return 0; return 1; }
static int call_shape(const char *w) {
    int n = (int)strlen(w);
    const char *s1 = memchr(w, '/', n);
    if (!s1) return call_core(w, n);
    const char *s2 = memchr(s1 + 1, '/', n - (int)(s1 + 1 - w));
    if (s2) return alnum14(w, (int)(s1 - w)) && call_core(s1 + 1, (int)(s2 - s1 - 1)) && alnum14(s2 + 1, (int)(w + n - s2 - 1));
    return (alnum14(w, (int)(s1 - w)) && call_core(s1 + 1, (int)(w + n - s1 - 1))) ||
           (call_core(w, (int)(s1 - w)) && alnum14(s1 + 1, (int)(w + n - s1 - 1)));
}
static int all_digits(const char *w) { if (!*w) return 0; for (; *w; w++) if (!isD(*w)) return 0; return 1; }
static int report_shape(const char *w) {       /* 5NN, 599, ENN, 579 ...: RST / its cut forms */
    if (strlen(w) != 3) return 0;
    return strchr("12345E", w[0]) && (isD(w[1]) || w[1] == 'N') && (isD(w[2]) || w[2] == 'N') && w[1] != '0';
}

static int cut_number(const char *w);

/* can the open word still become a call ([pre/]core[/suf], core = (L|LL|LD|DL) D{1,4} L{1,4})? A '/' keeps it open. */
static int call_viable(const char *w) {
    if (strchr(w, '/')) return 1;
    const int n = (int)strlen(w);
    for (int o = 0; o < 4; o++) {
        int k = 0;                                   /* the prefix part: how much of it w covers, consistently */
        const int need = o == 0 ? 1 : 2;
        int ok = 1;
        for (; k < need && k < n; k++) {
            const char c = w[k];
            const int want_u = o == 0 || o == 1 || (o == 2 && k == 0) || (o == 3 && k == 1);
            if (want_u ? !isU(c) : !isD(c)) { ok = 0; break; }
        }
        if (!ok) continue;
        if (k < need) return 1;                      /* w ends inside the prefix part */
        int d = 0; while (k + d < n && isD(w[k + d])) d++;
        if (d > 4) continue;
        if (k + d == n) return 1;                    /* ends in the digits (0..4 so far) */
        if (d == 0) continue;
        int l = 0; while (k + d + l < n && isU(w[k + d + l])) l++;
        if (l <= 4 && k + d + l == n) return 1;
    }
    return 0;
}

/* the open word can still close as something other than NONWORD */
static int word_viable(const dcwg *g, const char *w) {
    if (!*w) return 1;
    if (set_get(&g->wpre, w) >= 0 || call_viable(w) || all_digits(w) || cut_number(w)) return 1;
    const int n = (int)strlen(w);                    /* a report's prefix: 5, 5N, 59 ... */
    return n <= 3 && strchr("12345E", w[0]) && (n < 2 || isD(w[1]) || w[1] == 'N') && (n < 3 || isD(w[2]) || w[2] == 'N');
}

/* a cut number: serials and zones sent with T / O for 0, A for 1, N for 9, E for 5 ("T12", "A223", "2N"): 1-5
 * characters of those and digits, at least one digit (so "TEE" or "NE" stay words or non-words) */
static int cut_number(const char *w) {
    int n = 0, dig = 0;
    for (; w[n]; n++) {
        if (isD(w[n])) dig = 1;
        else if (!strchr("TOANE", w[n])) return 0;
    }
    return dig && n >= 1 && n <= 5;
}

static int classify(const dcwg *g, const char *w) {
    const int c = set_get(&g->words, w);
    if (c >= 0) return c;
    if (report_shape(w)) return GC_REPORT;
    if (all_digits(w)) return GC_NUM;
    if (call_shape(w)) return GC_CALL;
    if (cut_number(w)) return GC_NUM;
    return GC_NONWORD;
}

static int mem_has(const dcwm *m, const char *w) {
    if (!m) return 0;
    for (int i = 0; i < m->n; i++) if (!strcmp(m->w[i], w)) return 1;
    return 0;
}

typedef struct {
    double ac, gr;                /* acoustic (the biased dilated log-probs of the chosen symbols), grammar + priors */
    int sym, last;                /* run symbol (-1 blank run), 0 none / 1 char / 2 space (as dcwt) */
    long blank_run, keyup_run, keyup_best;
    int prev;                     /* class of the last closed word */
    int nw; char w[WMAX + 1];     /* the open word (nw > WMAX: too long, NONWORD) */
    uint64_t h;                   /* hash of the text so far: characters and word boundaries */
    signed char hist[HMAX];       /* symbol per pending frame */
} hyp;

typedef struct { double tot; int parent, sym; uint64_t h; int closes; double dgr; } cand;

/* look-ahead for ranking: an open word that can no longer become anything but NONWORD pays NONWORD's cost now (the
 * close adds the real cost to gr; this term only ranks), so a glued hypothesis does not win by paying later */
static double open_penalty(const dcwg *g, int prev, const char *w, int nw) {
    if (!g || nw == 0) return 0.0;
    if (nw <= WMAX && word_viable(g, w)) return 0.0;
    return g->lw * g->bigram[prev][GC_NONWORD];
}

typedef struct beam {
    int B; long D;
    const dcwg *g; dcwm *m;
    hyp *h, *nh; int n;
    cand *c; long capc;
    double (*dq)[NCLS]; signed char *kq; long nq;   /* pending frames: dilated unbiased log-probs, key-up */
} beam;

static uint64_t hmix(uint64_t h, int x) { return (h ^ (uint64_t)(x + 1)) * 1099511628211ULL; }

/* the grammar's score for hypothesis p closing its open word (0 if empty or no grammar) */
static double close_score(const beam *b, const hyp *p, int *cls) {
    *cls = p->prev;
    if (!b->g || p->nw == 0) return 0.0;
    const dcwg *g = b->g;
    const int c = p->nw > WMAX ? GC_NONWORD : classify(g, p->w);
    *cls = c;
    double s = g->lw * g->bigram[p->prev][c] + g->lb;
    if (c == GC_CALL) {
        double pr = 0.0;
        const int t = set_get(&g->dict, p->w);
        if (t >= 0 && t < 4) pr += g->tier[t];
        if (mem_has(b->m, p->w)) pr += g->mu;
        if (pr > g->delta) pr = g->delta;
        if (pr < -g->delta) pr = -g->delta;
        s += pr;
    }
    return s;
}

/* the hypothesis after symbol j at a frame with key-up `keyup` (the gap rules as apply(); their boundaries close the
 * word): returns 1 when a word closes before / at this symbol */
static int step_state(const dcwt *s, hyp *q, int j, int keyup) {
    int closes = 0;
    if (j == BLANK) {
        q->sym = -1;
        q->blank_run++;
        q->keyup_run = keyup ? q->keyup_run + 1 : 0;
        if (q->keyup_run > q->keyup_best) q->keyup_best = q->keyup_run;
        return 0;
    }
    if (j == q->sym) { q->blank_run = q->keyup_run = q->keyup_best = 0; return 0; }
    if (j == SPACE) {
        if (q->sym != SPACE) { closes = 1; q->last = 2; }
        q->sym = SPACE;
    } else {
        if (q->last == 1 && q->sym == -1) {
            const int gap = s->silence ? q->keyup_best >= s->sil_frames : q->blank_run >= s->gap_frames;
            if (gap) closes = 1;
        }
        q->sym = j; q->last = 1;
    }
    q->blank_run = q->keyup_run = q->keyup_best = 0;
    return closes;
}

static int beam_commit(dcwt *s, long L) {       /* frames 0 .. L-1 of the best hypothesis (index 0) to apply() */
    beam *b = s->bm;
    for (long i = 0; i < L; i++) if (apply(s, b->dq[i], b->h[0].hist[i], b->kq[i])) return -1;
    if (L) {
        memmove(b->dq, b->dq + L, (size_t)(b->nq - L) * sizeof *b->dq);
        memmove(b->kq, b->kq + L, (size_t)(b->nq - L));
        for (int k = 0; k < b->n; k++) memmove(b->h[k].hist, b->h[k].hist + L, (size_t)(b->nq - L));
        b->nq -= L;
    }
    return 0;
}

static int beam_frame(dcwt *s, const double *d, int keyup) {
    beam *b = s->bm;
    double r[NCLS], rmax = -INFINITY;
    memcpy(r, d, sizeof r);
    r[SPACE] += s->space_bias; r[BLANK] += s->blank_bias;
    int gbest = 0;                                        /* the greedy symbol (as frame(): lowest index on ties) */
    for (int j = 1; j < NCLS; j++) if (r[j] > r[gbest]) gbest = j;
    for (int j = 0; j < NCLS; j++) if (r[j] > rmax) rmax = r[j];
    const double prune = b->g && b->g->prune > 0 ? b->g->prune : 12.0;
    const int letters = b->g && b->g->letters;
    const int gap_sym = gbest == BLANK || gbest == SPACE;
    memcpy(b->dq[b->nq], d, sizeof b->dq[0]);
    b->kq[b->nq] = (signed char)keyup;
    /* candidates: every hypothesis x every class within `prune` of the frame's best (the argmax always) */
    long nc = 0;
    if (grow((void **)&b->c, &b->capc, (long)b->n * NCLS, sizeof(cand))) return -1;
    for (int k = 0; k < b->n; k++) {
        const hyp *p = &b->h[k];
        int ccls; const double csc = close_score(b, p, &ccls);
        for (int j = 0; j < NCLS; j++) {
            if (letters) { if (r[j] < rmax - prune && j != p->sym) continue; }
            else if (!(j == gbest || (gap_sym && (j == BLANK || j == SPACE) && r[j] >= rmax - prune))) continue;
            hyp q; q.sym = p->sym; q.last = p->last; q.blank_run = p->blank_run; q.keyup_run = p->keyup_run;
            q.keyup_best = p->keyup_best;
            const int closes = step_state(s, &q, j, keyup);
            uint64_t h = p->h;
            const int newc = j != BLANK && j != p->sym && j != SPACE;
            if (closes) h = hmix(h, 64);
            if (newc) h = hmix(h, j);
            cand *c = &b->c[nc++];
            c->dgr = closes ? csc : 0.0;
            double look = 0.0;                           /* the open word after this symbol */
            if (b->g) {
                char w2[WMAX + 2]; int n2; int pv = p->prev;
                if (closes) { n2 = 0; w2[0] = 0; if (p->nw) pv = ccls; } else { n2 = p->nw; memcpy(w2, p->w, sizeof p->w); }
                if (newc) { if (n2 < WMAX) { w2[n2] = CHARS[j]; w2[n2 + 1] = 0; } n2++; }
                look = open_penalty(b->g, pv, w2, n2);
            }
            c->tot = p->ac + p->gr + r[j] + c->dgr + look;
            c->parent = k; c->sym = j; c->h = h; c->closes = closes;
        }
    }
    /* merge (same text, same run symbol state: the better), keep the best B; ties keep the earlier (class order) */
    int top[BMAX]; int nt = 0;
    for (long i = 0; i < nc; i++) {
        cand *c = &b->c[i];
        const int qsym = c->sym == BLANK ? -1 : c->sym;
        int dup = -1;
        for (int t = 0; t < nt; t++) {
            const cand *o = &b->c[top[t]];
            if (o->h == c->h && (o->sym == BLANK ? -1 : o->sym) == qsym) { dup = t; break; }
        }
        if (dup >= 0) {
            if (c->tot > b->c[top[dup]].tot) {            /* replace, then restore the order */
                int t = dup; top[t] = (int)i;
                while (t > 0 && b->c[top[t]].tot > b->c[top[t - 1]].tot) { int x = top[t]; top[t] = top[t - 1]; top[t - 1] = x; t--; }
            }
            continue;
        }
        if (nt < b->B) top[nt++] = (int)i;
        else if (c->tot > b->c[top[nt - 1]].tot) top[nt - 1] = (int)i;
        else continue;
        int t = nt - 1;
        while (t > 0 && b->c[top[t]].tot > b->c[top[t - 1]].tot) { int x = top[t]; top[t] = top[t - 1]; top[t - 1] = x; t--; }
    }
    for (int t = 0; t < nt; t++) {                        /* build the new hypotheses */
        const cand *c = &b->c[top[t]];
        const hyp *p = &b->h[c->parent];
        hyp *q = &b->nh[t];
        memcpy(q->hist, p->hist, (size_t)b->nq);
        q->hist[b->nq] = (signed char)c->sym;
        q->sym = p->sym; q->last = p->last; q->blank_run = p->blank_run; q->keyup_run = p->keyup_run;
        q->keyup_best = p->keyup_best; q->prev = p->prev; q->nw = p->nw; memcpy(q->w, p->w, sizeof q->w);
        step_state(s, q, c->sym, keyup);
        q->ac = p->ac + r[c->sym];
        q->gr = p->gr + c->dgr;
        q->h = c->h;
        if (c->closes) {
            int cls; close_score(b, p, &cls);
            if (p->nw) q->prev = cls;
            q->nw = 0; q->w[0] = 0;
        }
        if (c->sym != BLANK && c->sym != SPACE && c->sym != p->sym) {
            if (q->nw < WMAX) { q->w[q->nw] = CHARS[c->sym]; q->w[q->nw + 1] = 0; }
            q->nw++;
        }
    }
    hyp *x = b->h; b->h = b->nh; b->nh = x; b->n = nt;
    b->nq++;
    /* commit the frames every hypothesis agrees on; past the delay bound, the best alone */
    long L = b->nq;
    for (int k = 1; k < b->n && L; k++) { long i = 0; while (i < L && b->h[k].hist[i] == b->h[0].hist[i]) i++; L = i; }
    if (b->nq >= b->D) { b->n = 1; L = b->nq; }
    return beam_commit(s, L);
}

static int beam_finish(dcwt *s) {               /* at the flush: close the open words, the best commits everything */
    beam *b = s->bm;
    if (!b->n) return 0;
    int best = 0; double bt = -INFINITY;
    for (int k = 0; k < b->n; k++) {
        int cls; const double t = b->h[k].ac + b->h[k].gr + close_score(b, &b->h[k], &cls);
        if (t > bt) { bt = t; best = k; }
    }
    if (best) memcpy(&b->h[0], &b->h[best], sizeof(hyp));
    b->n = 1;
    if (beam_commit(s, b->nq)) return -1;
    memset(&b->h[0], 0, sizeof(hyp)); b->h[0].sym = -1; b->h[0].h = 1469598103934665603ULL;   /* a new stream */
    return 0;
}

/* the grammar beam for this stream, before the first push: width 1..64, delay bound in seconds (< 30), grammar g
 * (NULL: acoustics only) and memory m (NULL: none) shared, not owned. 0 ok, -1 bad arguments or out of memory. */
DCWT_API int dcwt_set_beam(dcwt *s, int width, double delay_s, const dcwg *g, dcwm *m) {
    if (s->t || s->have_cur || width < 1 || width > BMAX) return -1;
    beam *b = calloc(1, sizeof *b);
    if (!b) return -1;
    b->B = width; b->g = g; b->m = m;
    b->D = (long)(delay_s * 3200.0 / 96.0); if (b->D < 1) b->D = 1; if (b->D > HMAX - 1) b->D = HMAX - 1;
    b->h = calloc(BMAX, sizeof(hyp)); b->nh = calloc(BMAX, sizeof(hyp));
    b->dq = calloc(HMAX, sizeof *b->dq); b->kq = calloc(HMAX, 1);
    if (!b->h || !b->nh || !b->dq || !b->kq) { free(b->h); free(b->nh); free(b->dq); free(b->kq); free(b); return -1; }
    b->n = 1; b->h[0].sym = -1; b->h[0].h = 1469598103934665603ULL;
    s->bm = b;
    return 0;
}

static void beam_free(beam *b) { if (b) { free(b->h); free(b->nh); free(b->dq); free(b->kq); free(b->c); free(b); } }

/* a grammar table (text, one entry a line, '#' comments):
 *   lw V | lb V | mu V | delta V | prune V | letters 0|1 | tier A|B|C V | bigram FROM TO LOGP (classes BOS PROC REPORT NUM CALL
 *   WORD NONWORD) | proc W | report W | num W | word W | dict A|B|C CALL
 * NULL: not readable or out of memory. */
DCWT_API dcwg *dcwg_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    dcwg *g = calloc(1, sizeof *g);
    if (!g) { fclose(f); return NULL; }
    g->lw = 1.0; g->delta = 2.0; g->prune = 12.0;
    char line[256], a[64], b[64], c[64];
    int ok = 1;
    while (ok && fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        const int n = sscanf(line, "%63s %63s %63s %63s", a, b, c, line + 200);
        if (n < 2) continue;
        if (!strcmp(a, "lw")) g->lw = atof(b);
        else if (!strcmp(a, "lb")) g->lb = atof(b);
        else if (!strcmp(a, "mu")) g->mu = atof(b);
        else if (!strcmp(a, "delta")) g->delta = atof(b);
        else if (!strcmp(a, "prune")) g->prune = atof(b);
        else if (!strcmp(a, "letters")) g->letters = atoi(b);
        else if (!strcmp(a, "tier") && n >= 3 && b[0] >= 'A' && b[0] <= 'D') g->tier[b[0] - 'A'] = atof(c);
        else if (!strcmp(a, "bigram") && n >= 4) {
            int x = -1, y = -1;
            for (int i = 0; i < GC_N; i++) { if (!strcmp(b, GC_NAMES[i])) x = i; if (!strcmp(c, GC_NAMES[i])) y = i; }
            if (x >= 0 && y >= 0) g->bigram[x][y] = atof(line + 200);
        }
        else if (!strcmp(a, "proc") || !strcmp(a, "report") || !strcmp(a, "num") || !strcmp(a, "word")) {
            const int cls = a[0] == 'p' ? GC_PROC : a[0] == 'r' ? GC_REPORT : a[0] == 'n' ? GC_NUM : GC_WORD;
            ok = !set_put(&g->words, b, (unsigned char)cls);
            char pre[64];
            for (size_t k = 1; ok && k <= strlen(b) && k < sizeof pre; k++) { memcpy(pre, b, k); pre[k] = 0; ok = !set_put(&g->wpre, pre, 0); }
        }
        else if (!strcmp(a, "dict") && n >= 3 && b[0] >= 'A' && b[0] <= 'D') ok = !set_put(&g->dict, c, (unsigned char)(b[0] - 'A'));
    }
    fclose(f);
    if (!ok) { set_free(&g->words); set_free(&g->wpre); set_free(&g->dict); free(g); return NULL; }
    return g;
}

DCWT_API void dcwg_free(dcwg *g) { if (g) { set_free(&g->words); set_free(&g->wpre); set_free(&g->dict); free(g); } }
DCWT_API int dcwg_class(const dcwg *g, const char *w) { return classify(g, w); }

/* a memory of the last `cap` calls of a track (the caller adds the calls it read; streams of the track share it) */
DCWT_API dcwm *dcwm_new(int cap) {
    dcwm *m = calloc(1, sizeof *m);
    if (!m || cap < 1) { free(m); return NULL; }
    m->w = calloc((size_t)cap, sizeof *m->w);
    if (!m->w) { free(m); return NULL; }
    m->cap = cap;
    return m;
}
DCWT_API void dcwm_add(dcwm *m, const char *w) {
    if (!m || !*w || strlen(w) > WMAX || mem_has(m, w)) return;
    strcpy(m->w[m->next], w);
    m->next = (m->next + 1) % m->cap;
    if (m->n < m->cap) m->n++;
}
DCWT_API void dcwm_free(dcwm *m) { if (m) { free(m->w); free(m); } }
