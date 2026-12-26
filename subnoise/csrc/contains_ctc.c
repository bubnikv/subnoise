/* Contains-CTC forward-backward with the analytic gradient: the fast path of subnoise/contains_ctc.py (same
 * numbers; the PyTorch version there is the reference and the test oracle).
 *
 * cctc(lp [B][T][C] log-probs, B, T, C, frag (concatenated), flen [B], blank, loss [B] (-log P(contains)),
 *      grad [B][T][C] (d loss / d lp = minus the posterior of emitting c at t among the containing paths))
 * States (k, c): k = KMP match length (L absorbing), c = the class emitted on the previous frame. Probabilities with
 * a per-frame scale (the forward's), so nothing underflows.
 * Built by subnoise/contains_ctc.py on first use (cc -O2 -shared) into engine/kernel/build/libcctc.so.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void kmp(const int *f, int L, int C, int *delta /* [(L+1) * C] */) {
    int *fail = calloc(L + 1, sizeof(int));
    int k = 0;
    for (int i = 1; i < L; i++) {
        while (k && f[i] != f[k]) k = fail[k];
        if (f[i] == f[k]) k++;
        fail[i + 1] = k;
    }
    for (int s = 0; s <= L; s++)
        for (int c = 0; c < C; c++) {
            if (s == L) { delta[s * C + c] = L; continue; }
            int q = s;
            while (q && f[q] != c) q = fail[q];
            delta[s * C + c] = (f[q] == c) ? q + 1 : 0;
        }
    free(fail);
}

__attribute__((visibility("default")))
int cctc(const float *lp, int B, int T, int C, const int *frag, const int *flen, int blank, double *loss, float *grad) {
    memset(grad, 0, sizeof(float) * (size_t)B * T * C);
    int off = 0;
    for (int b = 0; b < B; b++) {
        const int L = flen[b], K = L + 1, KC = K * C;
        const int *f = frag + off;
        off += L;
        if (L <= 0) { loss[b] = 0.0; continue; }
        const float *e = lp + (size_t)b * T * C;
        float *g = grad + (size_t)b * T * C;
        int *delta = malloc(sizeof(int) * KC);
        double *A = malloc(sizeof(double) * (size_t)T * KC), *Bt = malloc(sizeof(double) * KC),
               *Bn = malloc(sizeof(double) * KC), *p = malloc(sizeof(double) * C), *scale = malloc(sizeof(double) * T),
               *m = malloc(sizeof(double) * K), *S = malloc(sizeof(double) * K);
        if (!delta || !A || !Bt || !Bn || !p || !scale || !m || !S) {
            free(delta); free(A); free(Bt); free(Bn); free(p); free(scale); free(m); free(S);
            return -1;
        }
        kmp(f, L, C, delta);
        /* forward: A[t][k*C + c] (scaled so that each frame sums to 1) */
        double *a = A;
        memset(a, 0, sizeof(double) * KC);
        for (int c = 0; c < C; c++) {
            const double pc = exp((double)e[c]);
            if (c == blank) a[0 * C + c] += pc;
            else a[delta[0 * C + c] * C + c] += pc;
        }
        double logZ = 0.0;
        for (int t = 0; t < T; t++) {
            double *cur = A + (size_t)t * KC;
            if (t > 0) {
                const double *prv = A + (size_t)(t - 1) * KC;
                for (int c = 0; c < C; c++) p[c] = exp((double)e[(size_t)t * C + c]);
                for (int k = 0; k < K; k++) {
                    double s = 0.0;
                    for (int c = 0; c < C; c++) s += prv[k * C + c];
                    m[k] = s;
                }
                memset(cur, 0, sizeof(double) * KC);
                for (int k = 0; k < K; k++) {
                    cur[k * C + blank] += m[k] * p[blank];
                    for (int c = 0; c < C; c++) {
                        if (c == blank) continue;
                        const double old = prv[k * C + c];
                        cur[k * C + c] += old * p[c];                              /* repeat */
                        cur[delta[k * C + c] * C + c] += (m[k] - old) * p[c];      /* new label */
                    }
                }
            }
            double s = 0.0;
            for (int i = 0; i < KC; i++) s += cur[i];
            if (s <= 0) s = 1e-300;
            for (int i = 0; i < KC; i++) cur[i] /= s;
            scale[t] = s;
            logZ += log(s);
        }
        const double *aT = A + (size_t)(T - 1) * KC;
        double fin = 0.0;
        for (int c = 0; c < C; c++) fin += aT[L * C + c];
        if (fin <= 1e-280) {              /* cannot contain it (too short): as CTCLoss(zero_infinity) */
            loss[b] = 0.0;
            free(delta); free(A); free(Bt); free(Bn); free(p); free(scale); free(m); free(S);
            continue;
        }
        loss[b] = -(log(fin) + logZ);
        /* backward: Bt[k*C + c] = completion probability from state (k, c) after frame t, scaled by the same
         * per-frame factors; posterior of (t, k, c) = A[t] * Bt / fin */
        for (int i = 0; i < KC; i++) Bt[i] = 0.0;
        for (int c = 0; c < C; c++) Bt[L * C + c] = 1.0;
        for (int t = T - 1; t >= 0; t--) {
            const double *cur = A + (size_t)t * KC;
            for (int k = 0; k < K; k++)
                for (int c = 0; c < C; c++) {
                    const double gm = cur[k * C + c] * Bt[k * C + c] / fin;
                    if (gm > 0) g[(size_t)t * C + c] -= (float)gm;
                }
            if (t == 0) break;
            /* Bn (after frame t-1) from Bt (after frame t), emissions of frame t, divided by scale[t] */
            for (int c = 0; c < C; c++) p[c] = exp((double)e[(size_t)t * C + c]);
            for (int k = 0; k < K; k++) {
                double s = p[blank] * Bt[k * C + blank];
                for (int c = 0; c < C; c++)
                    if (c != blank) s += p[c] * Bt[delta[k * C + c] * C + c];
                S[k] = s;
            }
            for (int k = 0; k < K; k++)
                for (int c = 0; c < C; c++) {
                    double v = S[k];
                    if (c != blank) v += p[c] * (Bt[k * C + c] - Bt[delta[k * C + c] * C + c]);   /* repeat of c */
                    Bn[k * C + c] = v / scale[t];
                }
            double *tmp = Bt; Bt = Bn; Bn = tmp;
        }
        free(delta); free(A); free(Bt); free(Bn); free(p); free(scale); free(m); free(S);
    }
    return 0;
}
