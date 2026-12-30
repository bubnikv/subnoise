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

/* frame s->t: raw log-probs b, neighbours a / c (NULL at the stream edges), key-down logit k */
static int frame(dcwt *s, const float *a, const float *b, const float *c, float k) {
    double d[NCLS], m = -INFINITY, z = 0.0;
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
    int best = 0;
    for (int j = 0; j < NCLS; j++) d[j] -= lz;
    if (s->space_bias == 0.0 && s->blank_bias == 0.0) {
        for (int j = 1; j < NCLS; j++) if (d[j] > d[best]) best = j;
    } else {                                 /* calibrated read; d (the confidences) unbiased */
        double r[NCLS];
        memcpy(r, d, sizeof r);
        r[SPACE] += s->space_bias; r[BLANK] += s->blank_bias;
        for (int j = 1; j < NCLS; j++) if (r[j] > r[best]) best = j;
    }
    const long t = s->t++;
    const int keyup = k < 0.f;               /* key-down probability sigmoid(k) < 0.5 */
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

DCWT_API long dcwt_flush(dcwt *s) {
    s->nbuf = 0; s->buf[0] = 0; s->nev = 0;
    if (s->have_cur) {
        if (frame(s, s->have_prev ? s->prev : NULL, s->cur, NULL, s->cur_k)) return -1;
        s->have_cur = 0;
    }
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
